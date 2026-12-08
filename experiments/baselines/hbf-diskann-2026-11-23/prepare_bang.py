from pathlib import Path
p=Path('bang/BANG_Base/bang_search.cu')
s=p.read_text()
# Only expose the already existing host thread-count choice; keep default 64.
s=s.replace('m_objHostInst.numCPUthreads = 64;', 'm_objHostInst.numCPUthreads = getenv("BANG_THREADS") ? atoi(getenv("BANG_THREADS")) : 64;')
Path('bang/BANG_Base/bang_config.cu').write_text(s)
marker='//Needs to be set with expereince. set it to (2*L) if in doubt'
assert s.count(marker)==1
s=s.replace(marker,marker+'''
    const char* trace_path=getenv("BANG_TRACE");
    std::vector<unsigned> trace_parents;
    if(trace_path){trace_parents.assign(size_t(uMAX_PARENTS_PERQUERY+2)*numQueries,0xffffffffu);
      for(unsigned qi=0;qi<numQueries;qi++)trace_parents[qi]=m_objInputData.MEDOID;}
''')
marker='unsigned curreParent = m_objHostInst.parents[ii*(SIZEPARENTLIST)+jj];;'
assert s.count(marker)==1
s=s.replace(marker,marker+'''
    if(trace_path){if(iter>=uMAX_PARENTS_PERQUERY+2)abort();trace_parents[size_t(iter)*numQueries+ii]=curreParent;}
''')
marker='// Re-rnking end'
assert s.count(marker)==1
s=s.replace(marker,marker+'''
    if(trace_path){std::ofstream tr(trace_path,std::ios::binary);unsigned rows=uMAX_PARENTS_PERQUERY+2;
      tr.write((char*)&rows,4);tr.write((char*)&numQueries,4);
      tr.write((char*)trace_parents.data(),trace_parents.size()*4);}
''')
Path('bang/BANG_Base/bang_trace.cu').write_text(s)
