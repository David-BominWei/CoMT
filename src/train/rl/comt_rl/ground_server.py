"""CoMT grounding service for RL: object-phrase extraction (gpt-4o-mini) + SAM3 instance masks + assignment.

  CUDA_VISIBLE_DEVICES=<gpu> python -m comt_rl.ground_server --port 52001 --cache /path/to/mask_cache
POST /analyze {"items": [{"key", "text", "image", "images"?, "question"?}], "targets": bool, "version": 1|2}
     ->  {"results": [{"phrases", "dup", "grounded", "mask_path", "target_path"}]}
  * text: raw rollout text (with span tokens); image: absolute image path; key: unique id for the mask file
  * mask_path: npz with masks [n_sam,256,256] uint8 (zeros where ungrounded), valid [n_sam] bool, dup [n_sam] bool —
    object_depths [n_sam] (rank-normalized among grounded objects, 1 = nearest) -- the per-<sam>-span targets for
    the CoMT per-object losses, in text order (k-th <sam> span <-> k-th mask).
    v2 also saves every SAM3 candidate instance: cand_masks [M,256,256] uint8, cand_idx [n_sam,MAX_INST] int16
    (indices into cand_masks for the k-th span's phrase, -1 padded), cand_depth [M] (rank-normalized, 1 = nearest);
    the actor matches each span to the candidate its own decoded mask overlaps (comt_rl.actor_aux).
  * target_path (only with "targets": true): per-image npz (cached by md5 of the image path) with the v80 global
    targets: field [37,37,1024] DINOv2, levels [4,37,37,1024] DepthAnything, depth32 [32,32].
"""
import gc
import hashlib
import re
from PIL import Image as _PILImage
_PILImage.MAX_IMAGE_PIXELS = None          # v3mi has 711 images above 16 MP (wemath diagrams up to 176 MP): no bomb warning,
MAX_SIDE = 4096                             # and every image is capped to 4096 px on its long side before the teachers see it


def open_image(path, max_side=MAX_SIDE):
    """PIL RGB image capped to max_side on the long side (SAM3 masks are 256x256 and the fields 37x37, so nothing is lost)."""
    img = _PILImage.open(path).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), _PILImage.LANCZOS)
    return img

import torch
import argparse
import os
import threading
import subprocess
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import uvicorn
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel

from comt_rl.grounding import assign_masks  # noqa: E402
from comt_rl.phrases import build_prompt, parse_answer  # noqa: E402
from comt_rl import grounding_v2 as G2  # noqa: E402
from comt_rl.teachers import CoMTTeachers  # noqa: E402


def load_openai_key():
    """OPENAI_API_KEY from the environment, or from the .env file named by COMT_ENV_FILE (KEY=value lines)."""
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key and os.environ.get("COMT_ENV_FILE"):
        for line in open(os.environ["COMT_ENV_FILE"]):
            if line.startswith("OPENAI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set (export it, or point COMT_ENV_FILE to a .env file)")
    return key


class Item(BaseModel):
    key: str
    text: str
    image: str
    question: str = ""
    images: list[str] = []   # v2.7: all images of the prompt (falls back to [image]); spans are grounded against each


class Req(BaseModel):
    items: list[Item]
    targets: bool = False
    version: int = 1      # 2: grounding-quality reward features (comt_rl.grounding_v2)
    v24: bool = False     # version 2 only: v2.4 extraction (pointer markers, count targets) + count-aware coverage


HEAL_MIB = int(os.environ.get("GROUND_HEAL_MIB", "3072"))   # restart threshold on the server's own GPU memory after offload


_ORD = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3}
_CUE_RE = re.compile(r"(?:(first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:image|picture|photo|frame))|(?:(?:image|picture|photo|frame|img)\s*#?\s*([1-4]))", re.I)


_ABS_RE = re.compile(r"(?:search(?:ing|ed)?\s+(?:the\s+\w+\s+)?for|look(?:ing|ed)?\s+for|find|found|see|detect(?:ing)?|check(?:ing)?\s+for|any)\s+(?:(?:the|any|some|an|a)\b\s*)?([a-z][a-z\s-]{1,40}?)(?=[,.;:]|\s+(?:in|on|at|near|here|anywhere)\b)", re.I)


def absence_phrase(text, k):
    """v2.8: the object an <|sam_empty|> span claims absent when the extractor named none: the noun phrase the sentence
    before the span is searching for ('Searching for a horse, I find <empty>' -> 'horse'). None if nothing matches."""
    from .phrases import SPAN_RE as _SR
    starts = [m.start() for m in _SR["sam"].finditer(text)]
    if k >= len(starts):
        return None
    lo = max(0, starts[k] - 120, (starts[k - 1] + 1) if k else 0)
    cand = None
    for m in _ABS_RE.finditer(text[lo:starts[k]]):
        cand = m.group(1).strip()
    return cand or None


def span_image_cues(text, n):
    """v2.7: per SAM span, the image the surrounding text names ('in the second image', 'Image 2'), 0-based, or None.
    Looks at the text before the span (up to 160 chars back, not crossing the previous span)."""
    cues = []
    from .phrases import SPAN_RE as _SR
    starts = [m.start() for m in _SR["sam"].finditer(text)]
    for k, pos in enumerate(starts[:n]):
        lo = max(0, pos - 160, (starts[k - 1] + 1) if k else 0)
        cue = None
        for m in _CUE_RE.finditer(text[lo:pos]):
            cue = _ORD[m.group(1).lower()] if m.group(1) else int(m.group(2)) - 1
        cues.append(cue)
    return cues + [None] * max(0, n - len(cues))


def span_image_cues_cf(text, n, n_img):
    """v2.12: per SAM span (cue, near). cue = the 0-based image the text binds the span to, or None. near = True when the cue
    is in the legacy window (span_image_cues: <= 160 chars back, not crossing the previous span) -> a strict claim about that
    image; near = False when inherited from the LAST image named anywhere before the span (e.g. the "Image 2 at a glance:"
    lead-in of a per-image narration, which the legacy window saw for the first span after it only: 1% of the 2-image spans
    at steps 281-300 carried a near cue)."""
    from .phrases import SPAN_RE as _SR
    starts = [m.start() for m in _SR["sam"].finditer(text)]
    near = span_image_cues(text, n)
    out, last, cursor = [], None, 0
    for k, pos in enumerate(starts[:n]):
        c = G2.image_cue(text, cursor, pos, n_img)
        if c is not None:
            last = c
        cursor = pos
        out.append((near[k], True) if near[k] is not None else (last, False))
    return out + [(None, False)] * max(0, n - len(out))


def make_app(cache_dir, model="gpt-4o-mini", workers=32, targets=False, offload=False, noun_fallback=False, mi_assign="legacy",
             teachers=None, client=None, status_log=None):
    # mi_assign (v2.12, 2026-10-30): "legacy" = every span assigned against every image (v2.7); "bind" = span -> image first
    # (near cue strict, inherited cue preferred, else best score), then per-image instance assignment over that image's spans only.
    # noun_fallback (v2 only): when SAM3 finds nothing for a span's phrase ("dark visor"), retry with the plain category
    # the extractor also returns ("visor"); attribute-heavy phrases were the main cause of false "ungrounded" spans
    # v2.21 (2026-11-04, explicit service status): teachers / extractor client are injectable so the failure-injection tests
    # drive the whole request path on CPU with fakes that raise OOM / dtype / IO errors.
    if client is None:
        from openai import OpenAI
        client = OpenAI(api_key=load_openai_key())
    if teachers is None:
        teachers = CoMTTeachers("cuda", load=("sam", "dino", "depth") if targets else ("sam",))
    tdir = os.path.join(cache_dir, "targets")
    os.makedirs(tdir, exist_ok=True)

    def image_targets(img_path, img):
        """per-image v80 global targets, cached on disk; returns the npz path."""
        path = os.path.join(tdir, hashlib.md5(img_path.encode()).hexdigest()[:16] + ".npz")
        if os.path.exists(path):
            return path
        dense = teachers.depth_dense(img)
        tmp = path + ".tmp.npz"
        np.savez(tmp, field=teachers.dino_field(img), levels=teachers.depth_levels(img),
                 depth32=CoMTTeachers.depth_map32(dense).astype(np.float32))
        os.replace(tmp, path)
        return path
    gpu_lock = threading.Lock()
    pool = ThreadPoolExecutor(workers)
    os.makedirs(cache_dir, exist_ok=True)
    app = FastAPI()

    def extract(text):
        prompt, n = build_prompt(text)
        if n == 0:
            return []
        for _ in range(4):
            try:
                r = client.chat.completions.create(model=model, temperature=0, max_tokens=300,
                                                   messages=[{"role": "user", "content": prompt}])
                return parse_answer(r.choices[0].message.content, n)
            except Exception:
                continue
        return [None] * n

    def extract_v2(question, text, v24=False):
        """-> (targets, spans, extra); extra (v2.4 only): count_targets, pt_new, n_pt"""
        if v24:
            prompt, n, n_pt = G2.build_prompt_v24(question, text)
            parse = lambda a: G2.parse_answer_v24(a, n, n_pt)
        else:
            prompt, n = G2.build_prompt(question, text)
            parse = lambda a: (*G2.parse_answer(a, n), {})
        if prompt is None:
            return [], [], {}
        for _ in range(4):
            try:
                # 2026-10-30: 1000 tokens truncated the JSON at >=19 spans -> every phrase None -> every span "ungrounded"
                r = client.chat.completions.create(model=model, temperature=0, max_tokens=3000 if v24 else 2000,
                                                   response_format={"type": "json_object"},
                                                   messages=[{"role": "user", "content": prompt}])
                return parse(r.choices[0].message.content)
            except Exception:
                continue
        out = parse("")
        out[2]["extract_failed"] = True     # v2.21: four extractor failures = an explicit item failure (was: silently all spans ungrounded)
        return out

    if offload:
        teachers.to("cpu")

    # ---- v2.21: explicit per-image / per-item status, request log, and the offload race fix --------------------------------
    # Before: a teacher exception on one image was printed and swallowed; every span of every item on that image came back
    # "ungrounded" (no mask file), which the reward priced as junk or forgave as blind -- indistinguishable from SAM3 finding
    # nothing. And with --offload, request A's cleanup moved the teachers to the CPU while request B was between images
    # (122 "Input type (torch.FloatTensor) and weight type (CUDABFloat16Type)" / "mat1 and mat2 must have the same dtype"
    # failures on 2026-11-04 under concurrent clients). Now: the teachers stay on the GPU while ANY request is in flight
    # (pending counter), every image failure is classified (oom / dtype / io / other) with its stage (open / sam / targets),
    # every item carries svc_status ("ok" | "error"), svc_error and svc_components, the response carries a "status" block,
    # and one JSON line per request is appended to <cache>/svc_status.jsonl (svc_id, keys, failed items, failed images).
    # A genuine no-detection result stays status "ok" (its spans ungrounded as before).
    svc_id = f"{os.getpid()}:{int(time.time())}"
    t_start = time.time()
    status_path = status_log if status_log is not None else os.path.join(cache_dir, "svc_status.jsonl")
    counters = {"requests": 0, "requests_failed": 0, "items": 0, "items_failed": 0, "images_failed": 0, "by_kind": {}}
    counters_lock = threading.Lock()
    pending = [0]

    def _ts():
        return time.strftime("%Y-%m-%d %H:%M:%S")

    def _kind(exc):
        n, m = type(exc).__name__, str(exc).lower()
        if "outofmemory" in n.lower() or "out of memory" in m:
            return "oom"
        if "dtype" in m or "input type" in m or "same device" in m or "expected all tensors" in m:
            return "dtype"
        if isinstance(exc, (OSError, IOError)) or "cannot identify image" in m or "no such file" in m or "truncated" in m:
            return "io"
        return "other"

    def _img_fail(path, stage, exc):
        kind, msg = _kind(exc), f"{type(exc).__name__}: {exc}"[:200]
        with counters_lock:
            counters["images_failed"] += 1
            counters["by_kind"][kind] = counters["by_kind"].get(kind, 0) + 1
        print(f"[ground_server] {_ts()} image failure stage={stage} kind={kind} {path}: {msg}", flush=True)
        return {"stage": stage, "kind": kind, "msg": msg}

    def _log_status(req, out, t0, error=None):
        st = (out or {}).get("status") or {}
        n_failed = int(st.get("n_failed", len(req.items) if error else 0))
        rec = {"ts": _ts(), "t": round(time.time(), 1), "svc_id": svc_id, "n_items": len(req.items), "n_failed": n_failed, "elapsed_s": round(time.time() - t0, 1),
               "pending": pending[0], "keys": [it.key for it in req.items], "failed": st.get("failed", []),
               "images_failed": st.get("images_failed", []), "request_error": error}
        with counters_lock:
            counters["requests"] += 1
            counters["items"] += len(req.items)
            counters["items_failed"] += n_failed
            if error:
                counters["requests_failed"] += 1
        try:
            with open(status_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception as exc:
            print(f"[ground_server] {_ts()} cannot append {status_path}: {exc}", flush=True)
        if n_failed or error:
            print(f"[ground_server] {_ts()} request: {len(req.items)} items, {n_failed} failed" + (f", request error: {error}" if error else ""), flush=True)

    def _enter():
        with gpu_lock:
            pending[0] += 1
            if pending[0] == 1:
                teachers.to("cuda")      # stays on the GPU until the LAST in-flight request leaves (offload race fix)

    def _leave():
        with gpu_lock:
            pending[0] -= 1
            last = pending[0] <= 0
            if offload and last:
                teachers.to("cpu")
                gc.collect(); torch.cuda.empty_cache()   # release activation cache (huge images) before the RL rollout needs the GPU
        if offload and last:
            _heal_check()

    def _own_gpu_mib():
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
            return sum(int(m) for p, m in (l.split(",") for l in out.strip().splitlines() if "," in l) if int(p) == os.getpid())
        except Exception:
            return 0

    def _heal_check():
        """GPU memory still held after offload leaks into the RL job's share (V92d OOM'd twice at validation): log the largest
        live CUDA tensors, then exit after the response is sent; ground_server_loop.sh restarts the server with a clean GPU."""
        if not offload or HEAL_MIB <= 0:
            return
        mib = _own_gpu_mib()
        if mib <= HEAL_MIB:
            return
        big = []
        for o in gc.get_objects():
            try:
                if torch.is_tensor(o) and o.is_cuda:
                    big.append((o.numel() * o.element_size() / 2**20, tuple(o.shape), str(o.dtype)))
            except Exception:
                pass
        big.sort(reverse=True)
        print(f"[ground_server] heal: holding {mib} MiB after offload (torch allocated {torch.cuda.memory_allocated() / 2**20:.0f} MiB, "
              f"reserved {torch.cuda.memory_reserved() / 2**20:.0f} MiB, {len(big)} live cuda tensors, top {big[:12]}); restarting", flush=True)
        threading.Timer(2.0, lambda: os._exit(3)).start()

    @app.post("/analyze")
    def analyze(req: Req):
        t0 = time.time()
        try:
            _enter()
            out = _analyze_full(req)
        except Exception as exc:   # whole-request failure: logged with a timestamp + a status line, then HTTP 500 (the client retries)
            _log_status(req, None, t0, error=f"{type(exc).__name__}: {exc}"[:300])
            print(f"[ground_server] {_ts()} request of {len(req.items)} items failed: {type(exc).__name__}: {exc}"[:400], flush=True)
            raise
        finally:
            _leave()
        _log_status(req, out, t0)
        return out

    def _analyze_full(req):
        if req.version == 2:
            ext = list(pool.map(lambda it: extract_v2(it.question, it.text, req.v24), req.items))
            phrases = [[sp["phrase"] for sp in e[1]] for e in ext]
            # v2.8: an absence claim ("I find <empty>, there is no dog") often gets no phrase from the extractor; SAM3 must
            # still search SOMETHING to confirm or refute it, so fall back to the span's target / category
            from .phrases import sam_empty_flags
            for it, e, ph in zip(req.items, ext, phrases):
                flags = sam_empty_flags(it.text)
                for j, sp in enumerate(e[1]):
                    if j < len(flags) and flags[j] and not ph[j]:
                        ph[j] = sp.get("target") or sp.get("category") or absence_phrase(it.text, j)
                    if j < len(flags) and flags[j] and ph[j]:        # "no dog" / "any dogs" -> "dog(s)": SAM3 must search the object itself
                        ph[j] = re.sub(r"^(?:no|not any|any|none of the|zero)\s+", "", ph[j].strip(), flags=re.I) or ph[j]
        else:
            phrases = list(pool.map(lambda it: extract(it.text), req.items))
            ext = None
        return _analyze(req, phrases, ext)      # v2.21: the teachers are on the GPU from _enter() until _leave()

    def _analyze(req, phrases, v2ext=None):   # v2ext[i] = (targets, spans[, extra]) for version 2
        """v2.7 (2026-10-23): an item may carry several images (`images`); every span is grounded against each of them
        and keeps the image where its phrase is found with the highest SAM3 confidence (span_image, -1 = nowhere). The
        mask file and the result carry span_image; target_path joins the per-image target files with '|' (image k <->
        k-th gdino / gdepth block). Single-image items behave exactly as before."""
        items = req.items
        results = [None] * len(items)
        imgs_of = [list(it.images) if it.images else [it.image] for it in items]
        v2 = req.version == 2
        by_image = {}
        for i, paths in enumerate(imgs_of):
            for k, p in enumerate(paths):
                by_image.setdefault(p, []).append((i, k))
        cands_ik, tinst_ik, tpath_of, dense_of, low_ik = {}, {}, {}, {}, {}
        img_err = {}   # v2.21: image path -> {stage, kind, msg} for every image a teacher failed on
        from .phrases import sam_empty_flags
        empty_flags = [sam_empty_flags(it.text) for it in items]
        for img_path, pairs in by_image.items():
            need = [(i, k) for (i, k) in pairs if phrases[i]]
            if not (need or (req.targets and targets)):
                continue
            with gpu_lock:
                stage = "open"
                try:
                    img = open_image(img_path)
                except Exception as exc:
                    img = None
                    img_err[img_path] = _img_fail(img_path, stage, exc)
                try:   # one bad image must not fail the batch (or leave GPU memory pinned by a traceback)
                    stage = "sam"
                    if img is not None and need:
                        ids = sorted({i for i, _ in need})
                        cats = {i: [sp.get("category") for sp in v2ext[i][1]] if v2 and noun_fallback else [] for i in ids}
                        all_ph = sorted({p for i in ids for p in phrases[i] if p} |
                                        ({t for i in ids for t in v2ext[i][0]} if v2 else set()) |
                                        {c for i in ids for c in cats[i] if c})
                        cands = dict(zip(all_ph, teachers.sam_candidates(img, all_ph, max_per_text=G2.MAX_INST if v2 else 8,
                                                                         with_scores=v2)))
                        for i, k in need:
                            cands_ik[(i, k)] = [(cands.get(p, []) if p else []) or
                                                (cands.get(cats[i][j], []) if j < len(cats[i]) and cats[i][j] and p else [])
                                                for j, p in enumerate(phrases[i])]
                            if v2:
                                tinst_ik[(i, k)] = {t: [m for m, _ in cands.get(t, [])] for t in v2ext[i][0]}
                        # v2.8/2.9: every phrase WITHOUT a candidate at the normal confidence gets a LOW-confidence pass (0.3);
                        # found there = "SAM3 unsure": an object span is neither grounded nor contradicted, an absence claim
                        # neither confirmed nor false. Nothing even at 0.3 = contradicted object claim / confirmed absence.
                        low_ph = sorted({p for i in ids for p in phrases[i] if p and not cands.get(p)})
                        if low_ph:
                            try:
                                low = dict(zip(low_ph, teachers.sam_candidates(img, low_ph, max_per_text=4, threshold=G2.EMPTY_LOW_CONF, with_scores=True)))
                            finally:
                                teachers.sam_proc.confidence_threshold = 0.5      # restore SAM3's normal confidence for everything else
                            for i, k in need:
                                low_ik[(i, k)] = [bool(p) and not cands.get(p) and bool(low.get(p)) for j, p in enumerate(phrases[i])]
                    stage = "targets"
                    if img is not None and req.targets and targets:
                        tpath_of[img_path] = image_targets(img_path, img)
                        if need:
                            dense_of[img_path] = teachers.depth_dense(img)
                except Exception as exc:
                    img_err[img_path] = _img_fail(img_path, stage, exc)   # v2.21: explicit (was: a print, spans silently ungrounded)
                    exc = None
                    gc.collect(); torch.cuda.empty_cache()
        for i, it in enumerate(items):
            paths = imgs_of[i]; n_img = len(paths)
            tpaths = [tpath_of.get(p, "") for p in paths]
            tpath = "|".join(tpaths) if any(tpaths) else ""
            ph = phrases[i]
            have = [k for k in range(n_img) if (i, k) in cands_ik]
            if not ph or not have:
                results[i] = {"phrases": ph or [], "dup": [], "grounded": [], "mask_path": "", "target_path": tpath,
                              "n_images": n_img, "span_image": []}
                if v2:   # spans present but nothing groundable: all spans ungrounded
                    results[i].update(feats=[{"grounded": False, "dup": False, "target": sp.get("target"), "p": sp.get("p", 0.0),
                                              "area": 0.0, "s": 0.0, "h": 0.0, "image": -1} for sp in v2ext[i][1]],
                                      tgt=0.0, red=0.0, targets=v2ext[i][0], target_n={})
                    if req.v24:
                        results[i].update(cov=0.0, pt_new=v2ext[i][2].get("pt_new", 0),
                                          count_targets=v2ext[i][2].get("count_targets", []), expect={}, pt_refs=v2ext[i][2].get("pt_refs", []))
                continue
            n = len(ph)
            wheres = [sp.get("where") for sp in v2ext[i][1]] if v2 else None
            per_img = {}
            for k in have:
                if v2:
                    mk_, sk_, dk_ = G2.assign_scored(ph, cands_ik[(i, k)], wheres)
                else:
                    mk_, dk_ = assign_masks(ph, cands_ik[(i, k)]); sk_ = [1.0] * n
                per_img[k] = (mk_, sk_, dk_)
            masks, scores, dup, span_image = [None] * n, [0.0] * n, [False] * n, [-1] * n
            if mi_assign == "bind" and n_img > 1 and v2:
                # v2.12: (1) span -> image. A near cue names the image and is strict (phrase not found there = ungrounded); an
                # inherited cue is a preference with fallback; no cue = the image where the phrase scores highest. (2) per
                # image, assign_scored over THAT image's spans only, so image k's instance pool is exhausted by image k's spans
                # alone. Legacy ran every span against every image: with a per-image narration, image 2's spans had already
                # consumed image 1's instances (and vice versa), so a correct second-image enumeration was all duplicates.
                cues_cf = span_image_cues_cf(it.text, n, n_img)
                img_of = [-1] * n
                for j in range(n):
                    if not ph[j]:
                        continue
                    cj, near_ = cues_cf[j]
                    if cj is not None and cj in have and cands_ik[(i, cj)][j]:
                        img_of[j] = cj
                    elif cj is not None and near_ and cj in have:
                        continue                                        # named image, phrase not found there -> ungrounded
                    else:
                        best = None
                        for k in have:
                            cl = cands_ik[(i, k)][j]
                            if cl:
                                top = max(float(s) for _, s in cl)
                                if best is None or top > best[0]:
                                    best = (top, k)
                        if best is not None:
                            img_of[j] = best[1]
                for k in have:
                    sel = [j for j in range(n) if img_of[j] == k]
                    if not sel:
                        continue
                    ph_k = [ph[j] if j in sel else None for j in range(n)]
                    mk_, sk_, dk_ = G2.assign_scored(ph_k, cands_ik[(i, k)], wheres)
                    for j in sel:
                        masks[j], scores[j], dup[j], span_image[j] = mk_[j], sk_[j], dk_[j], k
                cues = [None] * n
            else:
                cues = span_image_cues(it.text, n) if n_img > 1 else [None] * n
            for j in (range(n) if not (mi_assign == "bind" and n_img > 1 and v2) else ()):   # legacy: best image per span: the image the text names if the phrase is found there, else the
                best = None      # grounded image with the highest confidence; else a duplicate somewhere; else nothing
                cj = cues[j]
                if cj is not None and cj in per_img:   # the text names an image: the claim is about THAT image only
                    mk_, sk_, dk_ = per_img[cj]
                    if mk_[j] is not None and not dk_[j]:
                        best = (sk_[j], cj)
                    elif mk_[j] is not None and dk_[j]:
                        masks[j], scores[j], dup[j], span_image[j] = mk_[j], sk_[j], True, cj
                        continue
                    else:
                        continue                        # phrase not found in the named image -> ungrounded
                else:
                    for k, (mk_, sk_, dk_) in per_img.items():
                        if mk_[j] is not None and not dk_[j] and (best is None or sk_[j] > best[0]):
                            best = (sk_[j], k)
                if best is not None:
                    k = best[1]; masks[j], scores[j], span_image[j] = per_img[k][0][j], per_img[k][1][j], k
                    continue
                for k, (mk_, sk_, dk_) in per_img.items():
                    if mk_[j] is not None and dk_[j]:
                        masks[j], scores[j], dup[j], span_image[j] = mk_[j], sk_[j], True, k
                        break
            cands_span = [cands_ik.get((i, span_image[j] if span_image[j] >= 0 else have[0]), [[]] * n)[j] for j in range(n)]
            feats, tgt, red = None, 0.0, 0.0
            if v2:
                feats, tgt, red = G2.features_multi(v2ext[i][1], masks, scores, dup, span_image, {k: tinst_ik.get((i, k), {}) for k in have})
            arr = np.stack([m if m is not None else np.zeros((256, 256), np.uint8) for m in masks])
            good = [j for j, (m, d) in enumerate(zip(masks, dup)) if m is not None and not d]
            od = np.zeros(len(masks), np.float32)
            for k in have:
                dense = dense_of.get(paths[k]); gk = [j for j in good if span_image[j] == k]
                if dense is not None and gk:
                    od[gk] = CoMTTeachers.object_depths([masks[j] for j in gk], dense)
            extra = {}
            if v2:   # all candidates per span (from the span's image), for the actor's decoded-mask matching
                uniq, cidx = {}, np.full((n, G2.MAX_INST), -1, np.int16)
                for j, cl in enumerate(cands_span):
                    ki = span_image[j] if span_image[j] >= 0 else have[0]
                    for t, (m, _) in enumerate(cl[:G2.MAX_INST]):
                        cidx[j, t] = uniq.setdefault(id(m), (len(uniq), m, ki))[0]
                ul = sorted(uniq.values(), key=lambda x: x[0]); cm = [m for _, m, _ in ul]
                cd = np.zeros(len(cm), np.float32)
                for k in have:
                    dense = dense_of.get(paths[k]); idxs = [q for q, (_, _, ki) in enumerate(ul) if ki == k]
                    if dense is not None and idxs:
                        cd[idxs] = CoMTTeachers.object_depths([cm[q] for q in idxs], dense).astype(np.float32)
                extra = dict(cand_masks=np.stack(cm).astype(np.uint8) if cm else np.zeros((0, 256, 256), np.uint8),
                             cand_idx=cidx, cand_depth=cd, cand_image=np.array([ki for _, _, ki in ul], np.int8))
            path = os.path.join(cache_dir, f"{it.key}.npz")
            np.savez_compressed(path, masks=arr, valid=np.array([m is not None for m in masks]), dup=np.array(dup),
                                object_depths=od, span_image=np.array(span_image, np.int8), n_images=np.int32(n_img), **extra)
            results[i] = {"phrases": ph, "dup": [bool(d) for d in dup], "target_path": tpath, "n_images": n_img,
                          "grounded": [m is not None and not d for m, d in zip(masks, dup)], "mask_path": path,
                          "span_image": [int(k) for k in span_image],
                          "low_found": [any(low_ik.get((i, k), [False] * n)[j] for k in have) for j in range(n)]}
            results[i]["empty_low_found"] = results[i]["low_found"]   # compat name
            if v2:
                target_n = {}
                for k in have:
                    for t, ms in tinst_ik.get((i, k), {}).items():
                        target_n[t] = target_n.get(t, 0) + len(ms)
                results[i].update(feats=feats, tgt=tgt, red=red, targets=v2ext[i][0], target_n=target_n,
                                  categories=[sp.get("category") for sp in v2ext[i][1]],
                                  wheres=[sp.get("where") for sp in v2ext[i][1]], via_category=[])
                if req.v24:
                    ct = v2ext[i][2].get("count_targets", [])
                    tinst_union = {}
                    for k in have:
                        for t, ms in tinst_ik.get((i, k), {}).items():
                            tinst_union.setdefault(t, []).extend(ms)
                    cov, expect = G2.coverage_v24(feats, masks, tinst_union, ct)
                    results[i].update(cov=cov, pt_new=v2ext[i][2].get("pt_new", 0), count_targets=ct, expect=expect,
                                      pt_refs=v2ext[i][2].get("pt_refs", []))
        # v2.21: per-item status. An item is "error" when its extractor exhausted its retries or any of its images failed at
        # any stage (open / sam / targets); the results above are unchanged (old clients see what they always saw), the
        # new clients (judge svc_strict) re-post the failed items and abort the step when they keep failing.
        failed = []
        for i, it in enumerate(items):
            errs = [img_err[p] for p in imgs_of[i] if p in img_err]
            ext_failed = bool(v2 and v2ext[i][2].get("extract_failed"))
            comp = {"extract": "error" if ext_failed else ("allnull" if (v2 and phrases[i] and all(p is None for p in phrases[i])) else "ok"),
                    "sam": next((f"error:{e['kind']}" for e in errs if e["stage"] in ("open", "sam")), "ok"),
                    "targets": next((f"error:{e['kind']}" for e in errs if e["stage"] == "targets"), "ok")}
            bad = ext_failed or bool(errs)
            msg = (("extract: 4 extractor failures; " if ext_failed else "") + "; ".join(f"{e['stage']}:{e['kind']}: {e['msg']}" for e in errs))[:300]
            results[i]["svc_status"] = "error" if bad else "ok"
            results[i]["svc_error"] = msg
            results[i]["svc_components"] = comp
            if bad:
                failed.append({"idx": i, "key": it.key, "error": msg, "components": comp})
        status = {"ok": not failed, "n_items": len(items), "n_failed": len(failed), "failed": failed, "svc_id": svc_id, "ts": _ts(),
                  "images_failed": [dict(image=p, **e) for p, e in img_err.items()]}
        return {"results": results, "status": status}

    @app.get("/health")
    def health():
        with counters_lock:
            c = json.loads(json.dumps(counters))
        return {"ok": True, "mi_assign": mi_assign, "status": True, "svc_id": svc_id, "pending": pending[0],
                "uptime_s": round(time.time() - t_start), "counters": c, "status_log": status_path}

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=52001)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--targets", action="store_true", help="also load DINOv2 + DepthAnything for the v80 targets (run B)")
    ap.add_argument("--offload", action="store_true", help="keep the teachers on CPU between requests (GPU shared with RL)")
    ap.add_argument("--noun-fallback", action="store_true", help="v2: retry a span's category when its phrase finds nothing")
    ap.add_argument("--mi-assign", choices=["legacy", "bind"], default="legacy", help="v2.12: multi-image span assignment (see make_app)")
    ap.add_argument("--status-log", default=None, help="v2.21: JSONL with one status line per request (default <cache>/svc_status.jsonl)")
    a = ap.parse_args()
    print(f"[ground_server] {time.strftime('%Y-%m-%d %H:%M:%S')} starting pid {os.getpid()} port {a.port} mi_assign={a.mi_assign} offload={a.offload} (v2.21 status)", flush=True)
    uvicorn.run(make_app(a.cache, targets=a.targets, offload=a.offload, noun_fallback=a.noun_fallback, mi_assign=a.mi_assign, status_log=a.status_log),
                host="127.0.0.1", port=a.port, log_level="warning")
