"""Additional timing controls. Never use their output as retrieval results."""
from bang_online import load,shape,windows,FROZEN,save_csv,measure,Path,sys,np,seen_hashes,json

def main(out,controls,build):
    libs={'dispatch':load(controls/'dispatch.so'),'compact':load(controls/'compact.so'),'directory':load(build/'planner.so')}
    nodes,_,_=windows(FROZEN,4)
    detail=[];summary=[]
    for b in (384,448,256,64,320,128,512):
        x,width,edges=shape(nodes,b)
        for l1 in [True,False]:
            lv='L1' if l1 else 'L0'
            for mode,lib in libs.items():
                pages,owners,counts,evt,wall,total,alloc=measure(lib,x,width,edges,l1,iterations=9)
                paid=evt*np.maximum(1,wall/evt.sum(2))[:,:,None]
                observed=np.median(paid,axis=0).sum(1)/len(x)
                summary.append(dict(B=b,level=lv,mode=mode,waves=len(x),main_us_wave=observed[0],sync_us_wave=observed[1]))
                for j in range(len(wall)):
                    for k in range(2):
                        detail.append(dict(B=b,level=lv,mode=mode,it=j,fence=k,wall=wall[j,k],event=total[j,k],billed=paid[j,k].sum()))
                print(summary[-1],flush=True)
    save_csv(out/'controls.csv',summary)
    save_csv(out/'repeats.csv',detail)
    (out/'inputs.json').write_text(json.dumps(seen_hashes,indent=2)+'\n')

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
