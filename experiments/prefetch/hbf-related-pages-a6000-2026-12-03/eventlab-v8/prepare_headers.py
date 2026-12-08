"""Add a read-only initial image loader to isolated copies, no ABI/state changes.
The existing EventLab library and its normal read/queue/cache machinery are reused.
"""
import sys,hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent;src=Path(sys.argv[1]);out=p/'include';manifest={}
for rel,marker,addition in [
 ('hbf_eventlab/runtime/nand_media_state.hpp','    void erase(PhysicalBlockKey);','''    // Experiment-only bootstrap: sparse immutable initial image, before requests.
    void import_initial_page(PhysicalNandAddress a,const PageData& data) {
        validate(block_of(a));
        if(a.byte_offset || a.page>=geometry_.pages_per_block)throw std::invalid_argument("image alignment/range");
        auto& b=blocks_[block_of(a)];
        if(b.unusable || !b.pages.emplace(a.page,data).second)throw std::logic_error("duplicate initial image page");
        b.next_page=std::max(b.next_page,PageId(a.page+1));
    }
'''),
 ('hbf_eventlab/runtime/device_driver.hpp','    void set_runtime_profile(RuntimeProfile& profile) {','''    // Read-only adapter calls only before any host transfer; no writes/reset/remap.
    void import_initial_page(ChannelAddress a,const PageData& data) {
        // Isolated immutable backing: insert each untouched page once, before its first submission.
        media_.import_initial_page(capacity_.inspect(a),data);
    }
''')]:
 text=(src/rel).read_text();assert text.count(marker)==1
 target=out/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(text.replace(marker,addition+marker))
 manifest[rel]=dict(source_sha256=hashlib.sha256(text.encode()).hexdigest(),patched_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
(p/'header_patch_manifest.json').write_text(json.dumps(manifest,indent=2))
