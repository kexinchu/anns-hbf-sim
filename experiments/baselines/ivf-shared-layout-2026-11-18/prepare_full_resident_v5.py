from pathlib import Path
p=Path(__file__).resolve().parent;s=(p/'gpu_full_resident_v4.py').read_text()
a=s.index('books=np.load');b=s.index('\nqueries=',a)
s=s[:a]+'''if a.bits==4:books=np.load(B/'residual-filter-subcenters.npy').reshape(8,16,16).copy()
else:
 pq_owner=faiss.read_ProductQuantizer(str(O/'pq8x6.faiss'));books=faiss.vector_to_array(pq_owner.centroids).reshape(8,64,16).copy()
 reference=json.loads((O/'pq_lifetime_audit.json').read_text())['reference_sha256'];assert hashlib.sha256(books.tobytes()).hexdigest()==reference
book_hash=hashlib.sha256(books.tobytes()).hexdigest()
''' + s[b:]
s=s.replace('book=cp.asarray(books)','book=cp.asarray(books);assert np.array_equal(cp.asnumpy(book,blocking=True),books)')
s=s.replace(' cpu_top=np.lexsort',' assert np.allclose(cpu_scores,scores,rtol=1e-6,atol=.25)\n cpu_top=np.lexsort')
s=s.replace('obj=dict(bits=a.bits','obj=dict(codebook_sha256=book_hash,bits=a.bits')
s=s.replace('gpu_full_resident_v4_','gpu_full_resident_v5_')
s=s.replace('V4 explicitpreallocatedarrays','V5 ownedFAISSPQobject+centroidhashverified. Explicitpreallocatedarrays')
(p/'gpu_full_resident_v5.py').write_text(s)
