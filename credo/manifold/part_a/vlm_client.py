import base64
import hashlib
import json
import os
import re
import socket
import sys
import time

MODEL_DIR = os.environ.get("CREDO_VLM", "Qwen/Qwen3-VL-32B-Instruct-FP8")
MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct-FP8"
QUEUE_ROOT = os.environ.get(
    "CREDO_QUEUE", "runs/vision"
)  # vlm_queue/, vlm_answers/, vlm_service/ live here
MAX_TOKENS = 256
IMAGES_PER_CALL = 1
MAX_IMAGES_PER_CALL = 2
RATIONALE_MAXLEN = 300  # characters (~40 English words at most)
CHOICES = ("1", "2", "undecidable")
CONFIDENCES = ("low", "medium", "high")
PROB_LOGPROBS = 20
TIMEOUT_S = 8 * 3600
POLL_S = 2.0
SEED = 0
ENGINE = dict(
    max_model_len=8192,
    limit_mm_per_prompt={"image": MAX_IMAGES_PER_CALL},
    gpu_memory_utilization=0.90,
    max_num_seqs=8,
    seed=SEED,
)

SYSTEM_PROMPT = (
    "Each image shows two versions of the same sensor over the same time period, labelled Version 1 and Version 2. "
    "The two versions are identical except inside the lightly shaded region. Each version is shown twice, as a close-up "
    "and as a long context (see the panel titles). The full-width panel shows three related sensors over the close-up "
    "span, each standardized and labelled with its correlation to this sensor. Where a blue band is drawn, it is the "
    "5-95% range of a forecast. Referring to the long-term behaviour before and after the shaded region and to the three "
    "related sensors, judge which version looks more like data this system would really produce, or answer that you "
    "cannot decide."
)


def user_prompt(n):
    if n == 1:
        return (
            'There is one image below. Give: choice "1" (Version 1 is more like real data), "2" (Version 2 is more '
            'like real data) or "undecidable"; confidence "low", "medium" or "high"; and a rationale of at most '
            "40 words. Answer with JSON only."
        )
    return (
        f'There are {n} images below. Judge each image independently. For each image give: choice "1" (Version 1 '
        f'is more like real data), "2" (Version 2 is more like real data) or "undecidable"; confidence "low", '
        f'"medium" or "high"; and a rationale of at most 40 words. Answer with JSON only.'
    )


def schema(n, choice_first=False):

    props = {
        "image": {"type": "integer", "enum": list(range(1, n + 1))},
        "choice": {"type": "string", "enum": list(CHOICES)},
        "confidence": {"type": "string", "enum": list(CONFIDENCES)},
        "rationale": {"type": "string", "maxLength": RATIONALE_MAXLEN},
    }
    order = (
        ["choice", "image", "confidence", "rationale"]
        if choice_first
        else ["image", "choice", "confidence", "rationale"]
    )
    item = {
        "type": "object",
        "properties": {k: props[k] for k in order},
        "required": list(order),
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"items": {"type": "array", "items": item, "minItems": n, "maxItems": n}},
        "required": ["items"],
        "additionalProperties": False,
    }


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def call_key(
    model_id, image_shas, max_tokens, temperature=0.0, system=None, user=None, sch=None, logprobs=None
):

    n = len(image_shas)
    d = dict(
        model=model_id,
        system=SYSTEM_PROMPT if system is None else system,
        user=user_prompt(n) if user is None else user,
        images=list(image_shas),
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        schema=schema(n) if sch is None else sch,
    )
    if logprobs:
        d["logprobs"] = int(logprobs)
    blob = json.dumps(d, sort_keys=True)
    return sha256(blob.encode())


_ITEM_RE = re.compile(
    r'"image"\s*:\s*(\d+)\s*,\s*"choice"\s*:\s*"(1|2|undecidable)"\s*,\s*"confidence"\s*:\s*"(low|medium|high)"'
    r'(?:\s*,\s*"rationale"\s*:\s*"((?:[^"\\]|\\.)*)")?'
)
_ITEM_RE_CF = re.compile(
    r'"choice"\s*:\s*"(1|2|undecidable)"\s*,\s*"image"\s*:\s*(\d+)\s*,\s*"confidence"\s*:\s*"(low|medium|high)"'
    r'(?:\s*,\s*"rationale"\s*:\s*"((?:[^"\\]|\\.)*)")?'
)
_CHOICE_START = re.compile(r'"choice"\s*:\s*"')


def strict_ok(text, n):

    try:
        obj = json.loads(text)
    except Exception:  # noqa: BLE001
        return False
    if (
        not isinstance(obj, dict)
        or set(obj) != {"items"}
        or not isinstance(obj["items"], list)
        or len(obj["items"]) != n
    ):
        return False
    seen = set()
    for it in obj["items"]:
        if not isinstance(it, dict) or set(it) != {"image", "choice", "confidence", "rationale"}:
            return False
        if (
            not isinstance(it["image"], int)
            or not 1 <= it["image"] <= n
            or it["choice"] not in CHOICES
            or it["confidence"] not in CONFIDENCES
            or not isinstance(it["rationale"], str)
            or len(it["rationale"]) > RATIONALE_MAXLEN
        ):
            return False
        seen.add(it["image"])
    return len(seen) == n


def parse_items(text, n):
    """-> list of n dicts(choice, confidence, rationale, parsed) indexed by image 1..n. Strict json first, then the lenient
    regex (truncated output); an image without a parsable item -> choice 'undecidable', confidence 'low', parsed False.
    """
    out = [dict(choice="undecidable", confidence="low", rationale="", parsed=False) for _ in range(n)]
    items = None
    try:
        obj = json.loads(text)
        items = obj.get("items") if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001  truncated / malformed -> lenient
        items = None
    if isinstance(items, list):
        for it in items:
            try:
                k = int(it["image"])
                ch, cf = str(it["choice"]), str(it["confidence"])
            except Exception:  # noqa: BLE001
                continue
            if 1 <= k <= n and ch in CHOICES and cf in CONFIDENCES and not out[k - 1]["parsed"]:
                out[k - 1] = dict(
                    choice=ch,
                    confidence=cf,
                    rationale=str(it.get("rationale", ""))[:RATIONALE_MAXLEN],
                    parsed=True,
                )
        return out
    for m in _ITEM_RE.finditer(text or ""):
        k = int(m.group(1))
        if 1 <= k <= n and not out[k - 1]["parsed"]:
            out[k - 1] = dict(
                choice=m.group(2),
                confidence=m.group(3),
                rationale=(m.group(4) or "")[:RATIONALE_MAXLEN],
                parsed=True,
            )
    for m in _ITEM_RE_CF.finditer(text or ""):
        k = int(m.group(2))
        if 1 <= k <= n and not out[k - 1]["parsed"]:
            out[k - 1] = dict(
                choice=m.group(1),
                confidence=m.group(3),
                rationale=(m.group(4) or "")[:RATIONALE_MAXLEN],
                parsed=True,
            )
    return out


def choice_probs(tok, token_ids, logprobs):

    import math

    ids = list(token_ids)
    full = tok.decode(ids)
    pre = [len(tok.decode(ids[:i])) for i in range(len(ids) + 1)]
    imgs = []
    try:
        imgs = [int(it.get("image")) for it in json.loads(full).get("items", [])]
    except Exception:  # noqa: BLE001
        imgs = [int(m.group(2)) for m in _ITEM_RE_CF.finditer(full)]
    out = []
    for j, m in enumerate(_CHOICE_START.finditer(full)):
        vs = m.end()
        i = next((k for k in range(len(ids)) if pre[k] <= vs < pre[k + 1]), None)
        row = dict(image=imgs[j] if j < len(imgs) else j + 1, p=None, mass_determined=0.0, pos=i)
        if i is None or logprobs is None or i >= len(logprobs) or not logprobs[i]:
            out.append(row)
            continue
        gap = full[pre[i] : vs]
        mass = {"1": 0.0, "2": 0.0, "undecidable": 0.0}
        det = tot = 0.0
        for tid, lp in logprobs[i].items():
            pr = math.exp(float(lp.logprob))
            tot += pr
            t = lp.decoded_token if getattr(lp, "decoded_token", None) is not None else tok.decode([tid])
            if not t.startswith(gap) or len(t) <= len(gap):
                continue
            k = {"1": "1", "2": "2", "u": "undecidable"}.get(t[len(gap)])
            if k:
                mass[k] += pr
                det += pr
        row.update(
            p={k: v / det for k, v in mass.items()} if det > 0 else None,
            mass_determined=round(det, 6),
            mass_top=round(tot, 6),
        )
        out.append(row)
    return out


def probs_by_image(rows, n):
    """worker rows (text order) -> list of n prob dicts (or None) indexed by image 1..n"""
    out = [None] * n
    for r in rows or []:
        k = int(r.get("image") or 0)
        if 1 <= k <= n and out[k - 1] is None:
            out[k - 1] = r.get("p")
    return out


def _atomic_json(path, obj, indent=1):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)


def _read_json(path):
    """parsed JSON or None (absent / half-visible on NFS)"""
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def queue_dirs(root=None):
    root = root or os.environ.get("CREDO_VLM_ROOT") or QUEUE_ROOT
    return dict(
        root=root,
        queue=os.path.join(root, "vlm_queue"),
        answers=os.path.join(root, "vlm_answers"),
        service=os.path.join(root, "vlm_service"),
    )


class VLMClient:

    def __init__(
        self,
        backend="queue",
        cache_dir=None,
        workdir=None,
        model_id=None,
        root=None,
        max_tokens=MAX_TOKENS,
        images_per_call=IMAGES_PER_CALL,
        timeout=None,
        poll=POLL_S,
        prob=False,
        **ignored,
    ):
        self.backend = "queue"
        self.model_id = model_id or os.environ.get("CREDO_VLM_MODEL_ID") or MODEL_ID
        self.dirs = queue_dirs(root)
        self.cache_dir = (
            cache_dir
            or os.environ.get("CREDO_VLM_CACHE")
            or (os.path.join(workdir, "vlm_cache") if workdir else None)
        )
        self.workdir = workdir
        self.max_tokens, self.images_per_call = int(max_tokens), int(images_per_call)
        assert 1 <= self.images_per_call <= MAX_IMAGES_PER_CALL, "V29 2.1: at most 2 images per request"
        self.timeout = float(
            timeout if timeout is not None else os.environ.get("CREDO_VLM_TIMEOUT", TIMEOUT_S)
        )
        self.poll = float(poll)
        self.prob = bool(prob)
        self.logprobs = PROB_LOGPROBS if self.prob else None
        self.ignored = sorted(
            k for k, v in ignored.items() if v is not None
        )  # e.g. old engine_kwargs / gpus
        self.last_worker = None

    # --------------------------------------------------------------------------------------------------- cache
    def _cache_path(self, key):
        return os.path.join(self.cache_dir, f"{key}.json") if self.cache_dir else None

    def _cache_get(self, key):
        p = self._cache_path(key)
        return _read_json(p) if p and os.path.exists(p) else None

    def _cache_put(self, key, entry, images):
        if not self.cache_dir:
            return
        os.makedirs(os.path.join(self.cache_dir, "img"), exist_ok=True)
        for b in images:
            ip = os.path.join(self.cache_dir, "img", sha256(b) + ".png")
            if not os.path.exists(ip):
                with open(ip + f".tmp{os.getpid()}", "wb") as f:
                    f.write(b)
                os.replace(ip + f".tmp{os.getpid()}", ip)
        _atomic_json(self._cache_path(key), entry)

    # ------------------------------------------------------------------------------------------------ backends
    def _request(self, key, idx, images):
        n = len(idx)
        req = dict(
            key=key,
            model_id=self.model_id,
            system=SYSTEM_PROMPT,
            user=user_prompt(n),
            schema=schema(n, self.prob),
            max_tokens=self.max_tokens,
            temperature=0.0,
            seed=SEED,
            images=[
                dict(sha256=sha256(images[i]), png_b64=base64.b64encode(images[i]).decode()) for i in idx
            ],
            created=time.time(),
            client=dict(host=socket.gethostname(), pid=os.getpid()),
        )
        if self.prob:
            req["logprobs"] = self.logprobs
        return req

    def _run_queue(self, pending, images):
        """pending: list of (key, [image indices]) -> {key: answer dict from vlm_answers}. Writes the missing requests to
        the queue and waits (no GPU, no vLLM here)."""
        qd, ad = self.dirs["queue"], self.dirs["answers"]
        os.makedirs(qd, exist_ok=True)
        os.makedirs(ad, exist_ok=True)
        t0 = time.time()
        res, n_queued = {}, 0
        for key, idx in pending:
            ans = _read_json(os.path.join(ad, f"{key}.json"))
            if ans is not None:
                res[key] = ans
                continue
            qp = os.path.join(qd, f"{key}.json")
            if not os.path.exists(qp):  # another cell may have queued the same key
                _atomic_json(qp, self._request(key, idx, images), indent=None)
                n_queued += 1
        waiting = [k for k, _ in pending if k not in res]
        while waiting:
            for k in list(waiting):
                ans = _read_json(os.path.join(ad, f"{k}.json"))
                if ans is not None:
                    res[k] = ans
                    waiting.remove(k)
            if not waiting:
                break
            if time.time() - t0 > self.timeout:
                hb = _read_json(os.path.join(self.dirs["service"], "heartbeat.json"))
                raise RuntimeError(
                    f"S3 A6: {len(waiting)} of {len(pending)} VLM requests unanswered after {self.timeout:.0f}s; "
                    f"queue {qd} (first {waiting[0]}); worker heartbeat: {json.dumps(hb)[:400]}"
                )
            time.sleep(self.poll)
        lat = [
            float(a["t_answered"]) - float(a["t_request_created"])
            for a in res.values()
            if a.get("t_answered") and a.get("t_request_created")
        ]
        self.last_worker = dict(
            seconds=round(time.time() - t0, 1),
            n_queued=n_queued,
            n_already_answered=len(pending) - n_queued,
            served_model=sorted({a.get("model_id", "?") for a in res.values()}),
            vllm_version=sorted({str(a.get("vllm_version", "?")) for a in res.values()}),
            max_latency_s=round(max(lat), 1) if lat else None,
            n_error=int(sum(1 for a in res.values() if a.get("error"))),
        )
        return {k: (a.get("text", ""), a.get("finish_reason"), a) for k, a in res.items()}

    def ask(self, images, calls, hints=None):
        hints = hints or [{} for _ in images]
        shas = [sha256(b) for b in images]
        if self.prob:
            keys = [
                call_key(
                    self.model_id,
                    [shas[i] for i in idx],
                    self.max_tokens,
                    sch=schema(len(idx), True),
                    logprobs=self.logprobs,
                )
                for idx in calls
            ]
        else:
            keys = [call_key(self.model_id, [shas[i] for i in idx], self.max_tokens) for idx in calls]
        probs = {}
        got, pending = {}, []
        for key, idx in zip(keys, calls):
            assert 1 <= len(idx) <= self.images_per_call
            ent = self._cache_get(key)
            if ent is not None:
                got[key] = (ent["text"], ent.get("finish_reason"), True)
                if self.prob:
                    probs[key] = ent.get("choice_probs")
            elif key not in {k for k, _ in pending}:
                pending.append((key, list(idx)))
        self.last_worker = None
        if pending:
            res = self._run_queue(pending, images)
            for key, idx in pending:
                text, fin, ans = res[key]
                got[key] = (text, fin, False)
                meta = (
                    {}
                    if ans is None
                    else {
                        k: ans.get(k)
                        for k in (
                            "vllm_version",
                            "served_model",
                            "error",
                            "t_request_created",
                            "t_answered",
                            "n_prompt_tokens",
                            "n_output_tokens",
                            "worker",
                        )
                    }
                )
                entry = dict(
                    key=key,
                    model_id=self.model_id,
                    backend=self.backend,
                    system_prompt_sha256=sha256(SYSTEM_PROMPT.encode()),
                    user_prompt=user_prompt(len(idx)),
                    images=[shas[i] for i in idx],
                    max_tokens=self.max_tokens,
                    text=text,
                    finish_reason=fin,
                    created=time.strftime("%F %T"),
                    answer=meta,
                )
                if self.prob:
                    probs[key] = None if ans is None else ans.get("choice_probs")
                    entry.update(
                        choice_probs=probs[key],
                        logprobs=self.logprobs,
                        logprobs_mode=None if ans is None else ans.get("logprobs_mode"),
                    )
                self._cache_put(key, entry, [images[i] for i in idx])
        answers = [None] * len(images)
        for key, idx in zip(keys, calls):
            text, fin, cached = got[key]
            items = parse_items(text, len(idx))
            ok = strict_ok(text, len(idx))
            pb = probs_by_image(probs.get(key), len(idx)) if self.prob else None
            for j, i in enumerate(idx):
                answers[i] = dict(
                    items[j],
                    json_ok=ok,
                    call_key=key,
                    cached=bool(cached),
                    finish_reason=fin,
                    image_sha256=shas[i],
                )
                if self.prob:
                    answers[i]["probs"] = pb[j]
        ukeys = list(dict.fromkeys(keys))
        n_of = {k: len(idx) for k, idx in zip(keys, calls)}
        info = dict(
            backend=self.backend,
            model_id=self.model_id,
            n_images=len(images),
            n_calls=len(calls),
            n_cached_calls=int(sum(1 for k in keys if got[k][2])),
            n_new_calls=len(pending),
            n_truncated=int(sum(1 for k in ukeys if got[k][1] == "length")),
            n_json_ok_calls=int(sum(1 for k in ukeys if strict_ok(got[k][0], n_of[k]))),
            n_unparsed=int(sum(1 for a in answers if a is not None and not a["parsed"])),
            call_keys=keys,
            worker=self.last_worker,
            cache_dir=self.cache_dir,
            queue_root=self.dirs["root"] if self.backend == "queue" else None,
            ignored_args=self.ignored,
        )
        return answers, info


# ------------------------------------------------------------------------------------- resident worker (vllm env only)
def _log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def _check_request(req, key):
    """-> (list of PNG bytes, None) or (None, error string). The key is recomputed from the request's own fields."""
    try:
        imgs = [base64.b64decode(im["png_b64"]) for im in req["images"]]
        shas = [sha256(b) for b in imgs]
        if shas != [im["sha256"] for im in req["images"]]:
            return None, "image sha256 mismatch"
        if not 1 <= len(imgs) <= MAX_IMAGES_PER_CALL:
            return None, f"{len(imgs)} images (limit {MAX_IMAGES_PER_CALL})"
        k = call_key(
            req["model_id"],
            shas,
            req["max_tokens"],
            req["temperature"],
            req["system"],
            req["user"],
            req["schema"],
            logprobs=req.get("logprobs"),
        )
        if k != key or req.get("key") != key:
            return None, "key mismatch"
        return imgs, None
    except Exception as e:  # noqa: BLE001
        return None, f"malformed request: {type(e).__name__}: {e}"


def _serve_main(argv):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--root", default=QUEUE_ROOT)
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--manifest-sha256", default="")
    ap.add_argument("--max-model-len", type=int, default=ENGINE["max_model_len"])
    ap.add_argument("--limit-mm-per-prompt", default=f"image={MAX_IMAGES_PER_CALL}")
    ap.add_argument("--gpu-memory-utilization", type=float, default=ENGINE["gpu_memory_utilization"])
    ap.add_argument("--max-num-seqs", type=int, default=ENGINE["max_num_seqs"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--mm-profile-size", default=""
    )  # e.g. 1280x960: profile the encoder with images of this size
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--quantization", default=None)
    ap.add_argument(
        "--batch", type=int, default=32
    )  # requests handed to one llm.chat (vLLM runs 8 at a time)
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--max-requests", type=int, default=0)  # tests: exit 0 after answering this many
    ap.add_argument("--fake", action="store_true")  # tests: no vLLM, answers 'undecidable' in the schema
    a = ap.parse_args(argv)
    d = queue_dirs(a.root)
    for k in ("queue", "answers", "service"):
        os.makedirs(d[k], exist_ok=True)
    os.makedirs(os.path.join(d["queue"], "done"), exist_ok=True)
    mm = dict(kv.split("=") for kv in a.limit_mm_per_prompt.split(","))
    engine = dict(
        model=a.model_dir,
        max_model_len=a.max_model_len,
        limit_mm_per_prompt={k: int(v) for k, v in mm.items()},
        gpu_memory_utilization=a.gpu_memory_utilization,
        max_num_seqs=a.max_num_seqs,
        seed=a.seed,
        enforce_eager=bool(a.enforce_eager),
    )
    if a.mm_profile_size:  # the A6 images are always render.W_PX x H_PX: vLLM's memory
        w, h = (
            int(x) for x in a.mm_profile_size.lower().split("x")
        )  # profile uses this size instead of the processor's
        lim = engine[
            "limit_mm_per_prompt"
        ]  # maximum image (16384 tokens); request limit unchanged; no video
        engine["limit_mm_per_prompt"] = dict(
            {k: v for k, v in lim.items() if k != "image"},
            image=dict(count=int(lim.get("image", MAX_IMAGES_PER_CALL)), width=w, height=h),
            video=0,
        )
    if a.quantization:
        engine["quantization"] = a.quantization
    host, gpu = socket.gethostname(), os.environ.get("CUDA_VISIBLE_DEVICES", "")
    hb_path = os.path.join(d["service"], "heartbeat.json")
    stop_path = os.path.join(d["service"], "STOP")
    state = dict(
        pid=os.getpid(),
        host=host,
        gpu=gpu,
        model_id=a.model_id,
        model_dir=a.model_dir,
        manifest_sha256=a.manifest_sha256,
        engine=engine,
        started=time.strftime("%F %T"),
        state="loading",
        n_answered=0,
        n_errors=0,
        n_json_ok=0,
        n_batches=0,
        vllm_version=None,
    )

    def beat(**kw):
        state.update(kw, last_beat=time.strftime("%F %T"), last_beat_t=time.time())
        _atomic_json(hb_path, state)

    beat()
    t0 = time.time()
    if a.fake:
        llm, version = None, "fake"
    else:
        import vllm
        from vllm import LLM

        version = getattr(vllm, "__version__", "?")
        llm = LLM(**engine)
    tok = None if llm is None else llm.get_tokenizer()
    lp_mode = "fake"
    if llm is not None:
        try:
            lp_mode = (
                str(llm.llm_engine.vllm_config.model_config.logprobs_mode)
                + " (grammar bitmask applied to the logits before the sampler)"
            )
        except Exception:  # noqa: BLE001
            lp_mode = "unknown"
    _log(f"engine ready in {time.time() - t0:.0f}s (vllm {version}); engine {json.dumps(engine)}")
    beat(state="serving", vllm_version=version, load_seconds=round(time.time() - t0, 1))
    warned, last_beat = set(), 0.0
    while True:
        if os.path.exists(stop_path):
            _log("STOP file present -> exit 0")
            beat(state="stopped")
            return 0
        try:
            names = sorted(n for n in os.listdir(d["queue"]) if n.endswith(".json") and len(n) == 69)
        except FileNotFoundError:
            names = []
        batch = []
        for n in names:
            key, qp = n[:-5], os.path.join(d["queue"], n)
            ap_ = os.path.join(d["answers"], n)
            if os.path.exists(ap_):  # answered once; the answer is the cache
                os.replace(qp, os.path.join(d["queue"], "done", n))
                continue
            req = _read_json(qp)
            if req is None:  # half-visible on NFS: next poll
                continue
            if req.get("model_id") != a.model_id:
                if key not in warned:
                    _log(
                        f"request {key} asks model {req.get('model_id')!r}, this worker serves {a.model_id!r}: left in queue"
                    )
                    warned.add(key)
                continue
            imgs, err = _check_request(req, key)
            batch.append((key, qp, req, imgs, err, os.path.getmtime(qp)))
            if len(batch) >= a.batch:
                break
        if not batch:
            if time.time() - last_beat > 15:
                beat()
                last_beat = time.time()
            time.sleep(a.poll)
            continue
        t_pick = time.time()
        good = [b for b in batch if b[4] is None]
        outs = {}
        if good and not a.fake:
            from vllm import SamplingParams
            from vllm.sampling_params import StructuredOutputsParams

            convs, sps = [], []
            for key, qp, req, imgs, err, _ in good:
                content = [{"type": "text", "text": req["user"]}]
                for k, b in enumerate(imgs, start=1):
                    if len(imgs) > 1:
                        content.append({"type": "text", "text": f"Image {k}:"})
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64," + base64.b64encode(b).decode()
                            },
                        }
                    )
                convs.append(
                    [{"role": "system", "content": req["system"]}, {"role": "user", "content": content}]
                )
                kw = dict(logprobs=int(req["logprobs"])) if req.get("logprobs") else {}
                sps.append(
                    SamplingParams(
                        temperature=float(req["temperature"]),
                        max_tokens=int(req["max_tokens"]),
                        seed=int(req.get("seed", a.seed)),
                        structured_outputs=StructuredOutputsParams(json=req["schema"]),
                        **kw,
                    )
                )

            def _probs(req, c):
                if not req.get("logprobs"):
                    return {}
                try:
                    return dict(
                        choice_probs=choice_probs(tok, c.token_ids, c.logprobs), logprobs_mode=lp_mode
                    )
                except Exception as e:  # noqa: BLE001
                    return dict(
                        choice_probs=None,
                        logprobs_mode=lp_mode,
                        probs_error=f"{type(e).__name__}: {e}"[:300],
                    )

            try:
                res = llm.chat(convs, sampling_params=sps, use_tqdm=False)
                for (key, qp, req, *_), o in zip(good, res):
                    c = o.outputs[0]
                    outs[key] = dict(
                        text=c.text,
                        finish_reason=c.finish_reason,
                        n_prompt_tokens=len(o.prompt_token_ids or []),
                        n_output_tokens=len(c.token_ids),
                        error=None,
                        **_probs(req, c),
                    )
            except Exception as e:  # noqa: BLE001  one by one, so a bad request cannot block the rest
                _log(f"batch of {len(good)} failed ({type(e).__name__}: {e}); retrying one by one")
                if "EngineDead" in type(e).__name__:
                    raise
                for (key, qp, req, *_), cv, sp in zip(good, convs, sps):
                    try:
                        o = llm.chat([cv], sampling_params=[sp], use_tqdm=False)[0]
                        c = o.outputs[0]
                        outs[key] = dict(
                            text=c.text,
                            finish_reason=c.finish_reason,
                            n_prompt_tokens=len(o.prompt_token_ids or []),
                            n_output_tokens=len(c.token_ids),
                            error=None,
                            **_probs(req, c),
                        )
                    except Exception as e1:  # noqa: BLE001
                        if "EngineDead" in type(e1).__name__:
                            raise
                        outs[key] = dict(
                            text="", finish_reason="error", error=f"{type(e1).__name__}: {str(e1)[:300]}"
                        )
        elif good:
            for key, qp, req, imgs, err, _ in good:
                outs[key] = dict(
                    text=json.dumps(
                        dict(
                            items=[
                                dict(
                                    image=k + 1, choice="undecidable", confidence="low", rationale="fake"
                                )
                                for k in range(len(imgs))
                            ]
                        )
                    ),
                    finish_reason="stop",
                    error=None,
                )
        t_gen = time.time() - t_pick
        for key, qp, req, imgs, err, mt in batch:
            o = outs.get(key) or dict(text="", finish_reason="error", error=err or "no output")
            n = len(req.get("images", [])) or 1
            ok = strict_ok(o["text"], n) if not o.get("error") else False
            if (
                req.get("logprobs") and a.fake and not o.get("error")
            ):  # tests: one-hot probabilities of the fake answer
                o = dict(
                    o,
                    choice_probs=[
                        dict(image=k + 1, p={"1": 0.0, "2": 0.0, "undecidable": 1.0}) for k in range(n)
                    ],
                    logprobs_mode="fake",
                )
            ans = dict(
                key=key,
                model_id=a.model_id,
                served_model=dict(model_dir=a.model_dir, manifest_sha256=a.manifest_sha256),
                vllm_version=version,
                engine=engine,
                temperature=req.get("temperature"),
                seed=req.get("seed", a.seed),
                max_tokens=req.get("max_tokens"),
                text=o["text"],
                finish_reason=o["finish_reason"],
                json_ok=ok,
                n_prompt_tokens=o.get("n_prompt_tokens"),
                n_output_tokens=o.get("n_output_tokens"),
                error=o.get("error"),
                batch_n=len(good),
                batch_gen_s=round(t_gen, 2),
                t_request_created=req.get("created", mt),
                t_picked=t_pick,
                t_answered=time.time(),
                worker=dict(host=host, pid=os.getpid(), gpu=gpu),
            )
            if req.get("logprobs"):
                ans.update(
                    logprobs=req.get("logprobs"),
                    choice_probs=o.get("choice_probs"),
                    logprobs_mode=o.get("logprobs_mode"),
                    probs_error=o.get("probs_error"),
                )
            _atomic_json(os.path.join(d["answers"], f"{key}.json"), ans)
            os.replace(qp, os.path.join(d["queue"], "done", f"{key}.json"))
            state["n_answered"] += 1
            state["n_errors"] += int(bool(o.get("error")))
            state["n_json_ok"] += int(ok)
        state["n_batches"] += 1
        _log(
            f"batch {state['n_batches']}: {len(batch)} requests ({len(good)} valid) in {t_gen:.1f}s; answered "
            f"{state['n_answered']} json_ok {state['n_json_ok']} errors {state['n_errors']}"
        )
        beat()
        last_beat = time.time()
        if a.max_requests and state["n_answered"] >= a.max_requests:
            beat(state="stopped")
            return 0


if __name__ == "__main__":
    if "--serve" in sys.argv[1:]:
        sys.exit(_serve_main(sys.argv[1:]))
    print(
        "usage: python -I vlm_client.py --serve --root DIR --model-dir DIR --model-id ID [engine flags]",
        file=sys.stderr,
    )
    sys.exit(2)
