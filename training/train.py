"""Release training: train.py <u24|gms25|b0> [--out DIR]. 6000 attempted steps, historical recipe (cellroi.trainer.train semantics: AdamW 2e-3 wd 1e-4, OneCycle pct .1, AMP FP16, clip 5, final weights), deterministic policy of v44, resume-safe.
Env RELEASE_SMOKE_STEPS / RELEASE_CKPT_EVERY / RELEASE_STOP_AT: technical smoke runs only."""
import sys, os, json, time, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import common as L
L.apply_determinism()
import numpy as np, torch, psutil
def locked_guard(ev, args):
    if ev == "open" and args and isinstance(args[0], (str, Path)):
        p = str(args[0]); OPENED.append(p)
        if "test_LOCKED" in p: raise RuntimeError("test_LOCKED access blocked: " + p)
OPENED = []; sys.addaudithook(locked_guard)
def main():
    kind = sys.argv[1]; assert kind in L.MODELS; SMOKE = int(os.environ.get("RELEASE_SMOKE_STEPS", "0")); NIT = SMOKE or L.STEPS; EVERY = int(os.environ.get("RELEASE_CKPT_EVERY", "250"))
    run = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else L.RES / ("smoke" if SMOKE else "runs") / kind
    run.mkdir(parents=True, exist_ok=True)
    if (run / "done.json").exists(): print("exists", kind); return
    lock = run / "run.lock"
    if lock.exists() and lock.read_text().split():
        pid = int(lock.read_text().split()[0])
        if pid != os.getpid() and psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower(): print("ACTIVE PROCESS HOLDS LOCK", pid); sys.exit(3)
    lock.write_text(str(os.getpid())); dev = "cuda"
    data = L.load_data(kind); sampler = L.make_sampler(kind, data); loss_fn = L.make_loss(["fg"])
    model = L.make_model(); ih = L.init_hash(model); n_par = sum(p.numel() for p in model.parameters()); assert n_par == 4367641; model.to(dev)
    if ih != L.INIT_HASH:
        assert sys.platform != "win32", "initialisation differs from the released training run"
        print("WARNING: initial weights differ from the released training run (other platform); results will not match bit for bit", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=L.LR, weight_decay=L.WD); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=L.LR, total_steps=NIT, pct_start=0.1); scaler = torch.amp.GradScaler(enabled=True)
    rng = np.random.default_rng(L.SEED); step = 0; ROWS = []; BH = []; EXP = {}; ck = run / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location=dev, weights_only=False); model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"]); step = s["step"]; rng.bit_generator.state = s["rng"]; sampler.load(s["sampler"]); ROWS, BH, EXP = s["rows"], s["bh"], s["exposure"]
        torch.set_rng_state(s["torch_rng"].cpu()); torch.cuda.set_rng_state(s["cuda_rng"].cpu()); print("[resume] step", step, flush=True)
    else: torch.manual_seed(L.SEED)
    model.train(); torch.cuda.reset_peak_memory_stats(); t_start = time.time(); s0 = step
    while step < NIT:
        t0 = time.perf_counter(); X, Y, W, info = sampler(rng); tprep = time.perf_counter() - t0; BH.append(L.H([X, Y, W]))
        for r in info:
            k = f"{r['seq']}|{r['t']}|{int(r['guided'])}"; EXP[k] = EXP.get(k, 0) + 1
        Xt, Yt, Wt = (torch.from_numpy(a).to(dev) for a in (X, Y, W))
        with torch.autocast(dev, dtype=torch.float16): o = model(Xt)
        loss = loss_fn({k: v.float() for k, v in o.items()}, Yt, Wt, None)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), L.CLIP)); sc0 = scaler.get_scale(); lr_now = sched.get_last_lr()[0]; scaler.step(opt); scaler.update(); skipped = scaler.get_scale() < sc0; sched.step(); step += 1; lv = float(loss.item()); assert np.isfinite(lv), "non-finite loss"
        v = Yt != 255
        ROWS.append(dict(step=step, loss=lv, grad_norm=gn, amp_skipped=bool(skipped), lr=lr_now, scale=scaler.get_scale(), prep_ms=1e3 * tprep, pos_px=int(((Yt == 1) & v).sum()), neg_px=int(((Yt == 0) & v).sum()), ignore_px=int((~v).sum())))
        if step % 100 == 0 or step == NIT: el = time.time() - t_start; print(f"  step {step}/{NIT} loss {lv:.4f} {(step - s0) / el:.2f} it/s", flush=True)
        if step % EVERY == 0 or step == NIT:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), step=step, rng=rng.bit_generator.state, sampler=sampler.state(), rows=ROWS, bh=BH, exposure=EXP, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), ck.with_suffix(".tmp")); ck.with_suffix(".tmp").replace(ck)
            if SMOKE and os.environ.get("RELEASE_STOP_AT") == str(step): os._exit(7)
    import pandas as pd
    pd.DataFrame(ROWS).to_csv(run / "training_log.csv", index=False); torch.save(model.state_dict(), run / "final_weights.tmp"); (run / "final_weights.tmp").replace(run / "final_weights.pt")
    sd = torch.load(run / "final_weights.pt", map_location="cpu"); fh = L.H([v.numpy() for v in sd.values()])
    (run / "batch_hashes.json").write_text(json.dumps(BH)); (run / "exposure.json").write_text(json.dumps(EXP))
    seqs = sorted(set(re.findall(r"raw_train[\\/][^\\/]+[\\/](\d\d)", " ".join(OPENED))))
    (run / "run.json").write_text(json.dumps(dict(model=kind, seed=L.SEED, attempted_steps=len(ROWS), successful_steps=len(ROWS) - sum(r["amp_skipped"] for r in ROWS), amp_skipped=sum(r["amp_skipped"] for r in ROWS), n_params=n_par, init_hash=ih, final_tensor_hash=fh, final_weights_sha256=L.sha_file(run / "final_weights.pt"), last_pt_sha256=L.sha_file(ck), batch_rolling=L.H([np.frombuffer("".join(BH).encode(), np.uint8)]),
        seconds_this_process=time.time() - t_start, peak_cuda_alloc_gb=torch.cuda.max_memory_allocated() / 1e9, peak_cuda_reserved_gb=torch.cuda.max_memory_reserved() / 1e9, rss_gb=psutil.Process().memory_info().rss / 1e9, sampler_state={k: v for k, v in sampler.state().items() if k != "g"}, sequence_dirs_opened=seqs, test_LOCKED_opened=any("test_LOCKED" in p for p in OPENED), runtime=L.runtime_settings()), indent=1))
    (run / "done.json").write_text(json.dumps(dict(model=kind, finished=time.time(), final_tensor_hash=fh))); lock.unlink(); print("done", kind, round(time.time() - t_start), "s", flush=True)
if __name__ == "__main__": main()
