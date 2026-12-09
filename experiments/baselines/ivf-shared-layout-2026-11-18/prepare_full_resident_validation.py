from pathlib import Path
p=Path(__file__).resolve().parent;s=(p/'gpu_full_resident_v6.py').read_text()
s=s.replace('for qi in (2817,5097,6824,6215):','for qi in np.random.default_rng(20261118).permutation(np.arange(2000))[:16]:\n qi=int(qi)')
s=s.replace("prepared.append((qi,graph,stream,output,(din,host,pin,workspace)));snap", "prepared.append((qi,graph,stream,output,(din,host,pin,workspace)));prepared[:]=prepared[-4:];snap")
s=s.replace('zip(rows,prepared)','zip(rows[-len(prepared):],prepared)')
s=s.replace('gpu_full_resident_v6_','gpu_full_resident_validation16_').replace('full_native_v6_','full_native_validation16_')
s=s.replace('obj=dict(codebook_sha256=','obj=dict(query_selection="seed20261118 permutation of validation IDs0..1999 first16 frozen before measurements; sequence only final4 retained queries",codebook_sha256=')
(p/'gpu_full_resident_validation16.py').write_text(s)
