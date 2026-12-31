"""Compare mapped victim exposure with the actual NAND senses and FTL publications."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

PAGE = 4096
STRIDE = 64


def run(server, root, name, mapping, threshold, adjacent, other, options, pages_requested):
    path = root / name
    path.mkdir()
    image, data, profile, trace = (path / key for key in ("image", "data", "profile", "trace"))
    # All five local pages contain independent bytes. The remainder of the
    # block is unprogrammed and cannot provide a victim with live data.
    corpus = {STRIDE*i:hashlib.shake_256(f"wordline-fixture-{i}".encode()).digest(PAGE) for i in range(5)}
    image.write_text("".join(f"{p}\n" for p in corpus))
    data.write_bytes(b"".join(corpus.values()))
    profile.write_text(f"threshold {threshold}\nself 0\nadjacent {adjacent}\nother {other}\nmap\n" +
                       "".join(f"{offset} {domain} {wl}\n" for offset,(domain,wl) in enumerate(mapping)))
    command = [str(server), str(image), "--ftl", "0", "2", "2", "2720000", "20000000", "100000000",
               "--pool", "1", "--wordline-profile", str(profile), *options]
    cmds = []
    for i in pages_requested:
        cmds.extend((f"READ rolling 1 {i*STRIDE*PAGE+64} 128", "DRAIN", "WL-DISTURB", "MAP 0"))
    env = {k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
    env.update(HBF_FTL_TRACE=str(trace), HBF_PAYLOAD_IMAGE=str(data))
    proc = subprocess.run(command, input="\n".join(cmds+["FTL","QUIT"])+"\n", text=True, env=env,
                          capture_output=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    output = [row.split() for row in proc.stdout.splitlines()]
    returns = [row for row in output if row[0]=="PAGE"]
    assert len(returns) == len(pages_requested)
    for i,row in zip(pages_requested,returns):
        assert int(row[1])==i*STRIDE*PAGE+64 and bytes.fromhex(row[-1])==corpus[i*STRIDE][64:192]
    snapshots = [list(map(int,row[1:])) for row in output if row[0]=="WL-DISTURB"]
    maps = [list(map(int,row[1:])) for row in output if row[0]=="MAP"]
    # This oracle explicitly updates every programmed victim in the physical
    # block. It uses only the emitted NAND events and the fixture page map.
    counts = {}
    peaks, expected, actual, commits, senses = [], [], [], [], []
    copying = False
    for line in trace.read_text().splitlines():
        f=line.split()
        if f[0]=="START":
            assert not copying
            copying=True
        elif f[0]=="COMMIT":
            assert copying
            copying=False
            commits.append(list(map(int,f[1:])))
        elif f[0]=="WL-CROSS":
            actual.append([*map(int,f[1:7]),f[7],int(f[8])])
        elif f[:2] in (["NAND","erase-finish"],["NAND","sense-issue"]):
            ch,die,bank,block,row = map(int,f[4:9])
            raw = (block*256*32+die*16+bank)*2+ch
            if f[1]=="erase-finish":
                counts.pop(raw,None)
                continue
            senses.append((raw,row))
            exposure=counts.setdefault(raw,{coord:0 for coord in mapping[:5]})
            old=max(exposure.values())
            domain,wl=mapping[row]
            for coord in exposure:
                if coord[0]==domain and coord[1]!=wl:
                    exposure[coord]+=adjacent if abs(coord[1]-wl)==1 else other
            peak=max(exposure.values())
            peaks.append(peak)
            victim=min(c for c in exposure if exposure[c]==peak)
            if old<threshold<=peak:
                expected.append([0,raw,row,*victim,peak,"copy" if copying else "foreground",int(f[2])])
    assert expected==actual
    assert snapshots[-1][1:4] == [len(senses),sum(x[6]=="foreground" for x in actual),
                                  sum(x[6]=="copy" for x in actual)]
    assert snapshots[-1][-1] == max(peaks)
    assert not copying
    return dict(policy=snapshots,first_two_sensed_pages=senses[:2],crossings=actual,commits=commits,
                final_map=maps[-1],returned=len(returns))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server",type=Path)
    parser.add_argument("--result",type=Path)
    args=parser.parse_args()
    linear=[(0,i) for i in range(256)]
    swapped=linear.copy()
    swapped[2],swapped[4]=swapped[4],swapped[2]
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory)
        cases={name:run(args.server.resolve(),root,name,mapping,8,4,1,[],[0,2])
               for name,mapping in (("near",linear),("far",swapped))}
        near,far=cases["near"],cases["far"]
        assert near["first_two_sensed_pages"]==far["first_two_sensed_pages"]==[(0,0),(0,2)]
        assert near["crossings"][0][3:7]==[0,1,8,"foreground"] and len(near["commits"])==1
        assert not far["crossings"] and not far["commits"] and far["policy"][-1][-1]==5
        assert near["final_map"][1]==1 and far["final_map"][1]==0
        copy=run(args.server.resolve(),root,"copy_cross",linear,4,3,2,["--cecc-at","0","1"],[0])
        assert len(copy["commits"])==1 and copy["policy"][-1][2:5]==[0,1,0]
        cases["copy_cross"]=copy
        repeat=run(args.server.resolve(),root,"reuse",linear,8,4,1,[],[0,2]*4)
        assert len(repeat["commits"])==4 and repeat["final_map"][1]==4
        cases["reuse"]=repeat
    if args.result:
        args.result.parent.mkdir(parents=True,exist_ok=True)
        args.result.write_text(json.dumps(cases,indent=2)+"\n")
    print("NAND-reconstructed exposure, partial prefixes, physical erases and publications verified.")


if __name__=="__main__":
    main()
