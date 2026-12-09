from pathlib import Path
import sys
for arg in sys.argv[1:]:
 root=Path(arg)
 p=root/'src/linux_aligned_file_reader.cpp';s=p.read_text()
 a='''                    remaining-= ret;'''
 b='''                    for (int64_t bc_i = 0; bc_i < ret; ++bc_i) {
                        const auto &bc_evt = evts[bc_i];
                        const uint64_t bc_expected = bc_evt.obj->u.c.nbytes;
                        if (bc_evt.res2 != 0 || static_cast<int64_t>(bc_evt.res) != static_cast<int64_t>(bc_expected)) {
                            std::cerr << "BC graph AIO completion length/error mismatch: expected=" << bc_expected
                                      << " res=" << static_cast<int64_t>(bc_evt.res) << " res2=" << bc_evt.res2 << std::endl;
                            exit(-1);
                        }
                    }
'''+a
 assert s.count(a)==1;s=s.replace(a,b);p.write_text(s)
 p=root/'src/aisaq_pq_reader.cpp';s=p.read_text()
 start=s.index('class aisaqPQReaderContext_uring :')
 end=s.index('aisaqPQReaderContext_uring::aisaqPQReaderContext_uring()',start)
 part=s[start:end];assert part.count('        uint32_t buff_offset;')==1
 part=part.replace('        uint32_t buff_offset;', '        uint32_t buff_offset;\n        uint32_t bc_expected_bytes;')
 s=s[:start]+part+s[end:]
 a='''            io_uring_sqe_set_data(sqe, io_data);'''
 b='''            io_data->bc_expected_bytes = read_sector_count * SECTOR_SIZE;
'''+a
 assert s.count(a)==1;s=s.replace(a,b)
 a='''            io_data = (struct aisaqPQReaderContext_aio::io_data *) (evts[i].data);
            do {'''
 b='''            io_data = (struct aisaqPQReaderContext_aio::io_data *) (evts[i].data);
            const uint64_t bc_expected = io_data->iocb.u.c.nbytes;
            if (evts[i].res2 != 0 || static_cast<int64_t>(evts[i].res) != static_cast<int64_t>(bc_expected)) {
                std::cerr << "BC PQ AIO completion length/error mismatch: expected=" << bc_expected
                          << " res=" << static_cast<int64_t>(evts[i].res) << " res2=" << evts[i].res2 << std::endl;
                exit(-1);
            }
            do {'''
 assert s.count(a)==1;s=s.replace(a,b)
 a='''        if (cqe->res <= 0) {
            std::cerr << "io_uring read io returned with error (cqe->res=" << cqe->res << ")" << std::endl;
            exit(-1);
        }'''
 b='''        const uint64_t bc_expected = io_data->bc_expected_bytes;
        if (static_cast<int64_t>(cqe->res) != static_cast<int64_t>(bc_expected)) {
            std::cerr << "BC PQ uring completion length/error mismatch: expected=" << bc_expected
                      << " res=" << cqe->res << std::endl;
            exit(-1);
        }'''
 assert s.count(a)==1;s=s.replace(a,b);p.write_text(s)
