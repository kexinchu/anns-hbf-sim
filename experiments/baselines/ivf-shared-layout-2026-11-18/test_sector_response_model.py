"""Analytic event-model checks. Execute only on the authorized remote CPU."""
from dataclasses import replace
import json
from sector_response_model import Parameters, simulate


def config(**changes):
    p=Parameters(banks=2,channels=1,bank_slots=2,page_window_per_channel=4,
                 command_credits_per_channel=8,ingress_capacity_bytes=4096,
                 final_sector_capacity_bytes=4096,sense_us=10,command_interval_us=0,
                 request_header_bytes=0,request_wire_bytes_per_us=64,request_fixed_latency_us=0,
                 response_header_bytes_per_command=0,response_header_bytes_per_beat=0,
                 response_wire_bytes_per_us=64,response_fixed_latency_us=0,
                 drain_payload_bytes_per_us=64,drain_fixed_latency_us=0)
    return replace(p,**changes)


def expect(name,pages,p,finish,commands,senses):
    r=simulate(pages,p,record_trace=True)
    assert abs(r['final_sector_ready_us']-finish)<1e-9,(name,r)
    assert r['commands']==commands and r['senses']==senses,(name,r)
    assert r['final_sector_write_bytes']==r['payload_bytes']==r['final_sector_retained_bytes']
    assert r['final_sector_reserved_bytes']==r['payload_bytes']
    return {'case':name,'expected_us':finish,'observed_us':r['final_sector_ready_us'],
            'commands':commands,'senses':senses,'trace':r['record_trace']}


def main():
    rows=[]
    rows.append(expect('one cold sector', {0:1},config(),12,1,1))
    rows.append(expect('first response before second command', {0:3},config(command_credits_per_channel=1),13,2,1))
    rows.append(expect('contiguous burst final beat then drain', {0:3},config(mode='contiguous_burst',read_burst_supported=True),14,1,1))
    rows.append(expect('two banks parallel sense global output', {0:1,1:1},config(),13,2,2))
    rows.append(expect('one bank double buffer sense serial', {0:1,2:1},config(),22,2,2))
    rows.append(expect('one slot waits prior accepted response', {0:1,2:1},config(bank_slots=1),23,2,2))
    rows.append(expect('one protocol credit waits response', {0:1,1:1},config(command_credits_per_channel=1),23,2,2))
    rows.append(expect('tiny RX retains until final store drain', {0:1,1:1},config(ingress_capacity_bytes=64),14,2,2))
    rows.append(expect('request spacing distinct from response rate', {0:1,1:1},config(command_interval_us=5),17,2,2))
    rows.append(expect('wire header and fixed path latency', {0:1},config(request_header_bytes=8,request_wire_bytes_per_us=8,response_header_bytes_per_command=16,response_fixed_latency_us=2),15.25,1,1))
    rows.append(expect('page window independent from credits', {0:1,1:1},config(page_window_per_channel=1),23,2,2))
    # Full store must hold both sectors, regardless of a reusable RX FIFO.
    try:
        simulate({0:3},config(final_sector_capacity_bytes=64))
    except AssertionError as exc:
        assert 'final sector storage' in str(exc)
    else:
        raise AssertionError('undersized final store accepted')
    try:
        simulate({0:3},config(mode='contiguous_burst'))
    except AssertionError:
        pass
    else:
        raise AssertionError('unsupported burst accepted')
    print(json.dumps({'passed':len(rows)+2,'cases':rows},indent=2))


if __name__=='__main__':main()
