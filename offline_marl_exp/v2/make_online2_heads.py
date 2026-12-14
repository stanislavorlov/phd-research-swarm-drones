"""
make_online2_heads.py -- writes online2_heads.py, a copy of online2.py with one extra flag, --scratch_heads.

Audit P2 S5 / P2 threats "Architecture confound": the from-scratch run uses a plain Gaussian head (opts mdn_k=0,
chunk=1), while the warm starts carry converted mixture-density and chunk heads. With --scratch_heads, a --scratch
run keeps the checkpoint's own architecture (MDN K=5 + chunk head) and only re-initializes the weights, so the
+45.2 at 450 iterations can be split into "starting weights" and "head architecture".

    python3 make_online2_heads.py            # creates online2_heads.py next to online2.py; online2.py is untouched

NOTE: written without being executed by its author. It refuses to write if the expected line is not found.
"""
import pathlib, sys

src = pathlib.Path("online2.py").read_text()
old_arg = '    ap.add_argument("--scratch", action="store_true"'
new_arg = ('    ap.add_argument("--scratch_heads", action="store_true", help="with --scratch: keep the checkpoint\'s MDN and chunk heads (random weights)")\n'
           + old_arg)
old_opts = 'opts = dict(torch.load(a.ckpt.format(s=s), weights_only=False)["opts"], mdn_k=0, chunk=1)'
new_opts = ('opts = dict(torch.load(a.ckpt.format(s=s), weights_only=False)["opts"])\n'
            '                if not a.scratch_heads:\n'
            '                    opts.update(mdn_k=0, chunk=1)')
for o in (old_arg, old_opts):
    if src.count(o) != 1:
        sys.exit(f"online2.py has changed: expected exactly one occurrence of:\n  {o}\nNothing written.")
out = src.replace(old_arg, new_arg).replace(old_opts, new_opts)
pathlib.Path("online2_heads.py").write_text(out)
print("wrote online2_heads.py (online2.py unchanged)")
