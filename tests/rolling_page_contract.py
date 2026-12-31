"""Completion-driven refill, subpage payloads and repeated physical senses."""
from pathlib import Path
import subprocess
import sys
import tempfile


def run(server, image, commands):
    return subprocess.run([server, str(image)], input="\n".join(commands + ["QUIT", ""]),
                          text=True, capture_output=True, timeout=30)


def main():
    server = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp) / "pages.txt"
        pages = [*range(0, 256, 32), *range(1, 9)]
        image.write_text("".join(f"{p}\n" for p in sorted(pages)))
        args = " ".join(f"{p * 4096} 4096" for p in pages)
        times, completion_order = {}, {}
        for policy in ("wave", "rolling", "bank"):
            result = run(server, image, ["BEGIN", f"READ {policy} {len(pages)} {args}"])
            result.check_returncode()
            ready, begin, *records, end = result.stdout.splitlines()
            assert (ready, begin) == ("READY 8", "BEGIN 0")
            done = [line.split() for line in records]
            assert all(state == "PAGE" and size == "4096" for state, _, size, _ in done)
            assert sorted(int(address) for _, address, _, _ in done) == sorted(p * 4096 for p in pages)
            completed = [int(tick) for _, _, _, tick in done]
            assert sorted(completed) == completed
            state, t, senses, repeats, cross, peak = end.split()
            assert state == "READ" and (senses, repeats, cross, peak) == ("16", "0", "0", "8")
            times[policy] = int(t)
            completion_order[policy] = [int(address) // 4096 for _, address, _, _ in done]
        assert times["rolling"] < times["wave"], times
        # Bank-first must change service order. Bank skew can make it slower.
        assert completion_order["bank"] != completion_order["rolling"]
        assert any(p % 32 for p in completion_order["bank"][:8])
        pressure = f"READ rolling 2 {32 * 4096} 2048 {64 * 4096} 2048"
        late = "READ rolling 1 2048 2048"
        result = run(server, image, ["BEGIN", "READ rolling 1 0 2048", pressure, late])
        result.check_returncode()
        assert result.stdout.splitlines()[-1].split()[2:] == ["1", "1", "0", "1"]
        result = run(server, image, ["BEGIN", "READ rolling 1 0 2048", pressure, "BEGIN", late])
        result.check_returncode()
        assert result.stdout.splitlines()[-1].split()[2:] == ["1", "0", "1", "1"]
        # Two physical senses make block 0 due. A third read of that block waits
        # for the rewrite while an independent channel keeps serving requests.
        seq = [0, 32, 64, 1]
        addresses = " ".join(f"{x*4096} 4096" for x in seq)
        rewrite_ps = 1_000_000_000
        controlled = subprocess.run([server, str(image), "2", str(rewrite_ps)],
            input=f"BEGIN\nREAD rolling 4 {addresses}\nMAINT\nQUIT\n",
            text=True, capture_output=True, check=True)
        lines = controlled.stdout.splitlines()
        assert lines[-1] == f"MAINT 1 {rewrite_ps}"
        ends = {int(addr)//4096:int(t) for kind, addr, _, t in
                (x.split() for x in lines if x.startswith("PAGE "))}
        assert ends[1] < rewrite_ps < ends[64] and ends[32] < ends[64]
        for bad in ("READ bank 1 8192 3072", "READ bank 1 36864 4096",
                    "READ bank 2 0 2048 2048 2048"):
            assert run(server, image, [bad]).returncode != 0
    print("PASS exact read receipts, rolling refill, bank scheduling and repeated sense scopes")


if __name__ == "__main__":
    main()
