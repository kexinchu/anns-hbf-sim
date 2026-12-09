"""Finite selected-sector HBF reference. CPU event simulation, no CUDA dependency.

All page masks are ready at t=0. Cold pages use a first-response-before-rest gate.
Bank slots retire in FIFO order after all page responses have reached reserved
receiver FIFO space. A charged drain writes each response to its unique final
sector destination. Final sector storage is reserved for the complete union before
issue and stays retained through later scoring. RX FIFO reservations alone recycle.
Drain rate is an assumption, not measured GPU ingress. Scoring is outside this stage.
"""
from collections import deque
from dataclasses import dataclass, asdict
import heapq
import math


@dataclass(frozen=True)
class Parameters:
    banks: int
    channels: int
    bank_slots: int
    page_window_per_channel: int
    command_credits_per_channel: int
    ingress_capacity_bytes: int
    final_sector_capacity_bytes: int
    sense_us: float
    command_interval_us: float
    request_header_bytes: int
    request_wire_bytes_per_us: float
    request_fixed_latency_us: float
    response_header_bytes_per_command: int
    response_header_bytes_per_beat: int
    response_wire_bytes_per_us: float
    response_fixed_latency_us: float
    drain_payload_bytes_per_us: float
    drain_fixed_latency_us: float
    rx_location: str = 'assumed_endpoint_sram'
    mode: str = 's64'
    read_burst_supported: bool = False

    def check(self):
        assert self.banks > 0 and self.channels > 0 and self.banks % self.channels == 0
        assert min(self.bank_slots, self.page_window_per_channel, self.command_credits_per_channel) > 0
        assert self.ingress_capacity_bytes >= 64 and self.final_sector_capacity_bytes >= 64
        assert self.rx_location == 'assumed_endpoint_sram', 'GDDR RX requires additional write/read service resources'
        assert self.mode in ('s64', 'contiguous_burst')
        assert self.mode != 'contiguous_burst' or self.read_burst_supported
        assert min(self.sense_us, self.command_interval_us, self.request_fixed_latency_us,
                   self.response_fixed_latency_us, self.drain_fixed_latency_us) >= 0
        assert min(self.request_header_bytes, self.response_header_bytes_per_command,
                   self.response_header_bytes_per_beat) >= 0
        assert min(self.request_wire_bytes_per_us, self.response_wire_bytes_per_us,
                   self.drain_payload_bytes_per_us) > 0


@dataclass
class Page:
    key: int
    bank: int
    commands: list
    sent: int = 0
    accepted: int = 0
    open_complete: bool = False
    resident: bool = False
    opening_id: int = -1


def command_runs(mask, mode):
    assert 0 < int(mask) < (1 << 64)
    sectors = [s for s in range(64) if int(mask) >> s & 1]
    if mode == 's64':
        return [(s, 1) for s in sectors]
    runs = []
    for sector in sectors:
        if runs and runs[-1][0] + runs[-1][1] == sector:
            first, size = runs[-1]
            runs[-1] = first, size + 1
        else:
            runs.append((sector, 1))
    assert sum(size for _, size in runs) == len(sectors)
    return runs


def simulate(page_masks, parameters, bank_map=None, record_trace=False):
    """Return stage completion and invariants for a unique page->sector-mask map.

    Default mapping deliberately matches the legacy logical model: bank=key%B,
    channel=bank%C. Namespaced page keys are not a physical address-map claim.
    The caller supplies a different exposed physical mapping explicitly if needed.
    """
    p = parameters
    p.check()
    pages = {}
    waiting = [deque() for _ in range(p.banks)]
    commands = {}
    expected_payload = 0
    for key, mask in sorted(page_masks.items()):
        key = int(key)
        bank = key % p.banks if bank_map is None else int(bank_map[key])
        assert 0 <= bank < p.banks
        runs = command_runs(mask, p.mode)
        assert max(n * 64 for _, n in runs) <= p.ingress_capacity_bytes
        pages[key] = Page(key, bank, runs)
        waiting[bank].append(key)
        expected_payload += int(mask).bit_count() * 64
    assert expected_payload <= p.final_sector_capacity_bytes, 'final sector storage cannot retain complete union through scoring'
    slots = [deque() for _ in range(p.banks)]
    active = [deque() for _ in range(p.channels)]
    sensing = [False] * p.banks
    sense_wait = [deque() for _ in range(p.banks)]
    credits = [0] * p.channels
    page_count = [0] * p.channels
    next_issue = [0.0] * p.channels
    request_free = [0.0] * p.channels
    wake_time = [math.inf] * p.channels
    response_ready = [deque() for _ in range(p.channels)]
    response_busy = [False] * p.channels
    drain_ready = deque()
    drain_busy = False
    reserved = accepted_bytes = drained_bytes = 0
    command_id = sequence = 0
    events = []
    trace = []
    issued_count = accepted_count = senses = 0
    request_wire_bytes = response_wire_bytes = 0
    output_complete = assembly_complete = 0.0
    peak_reserved = peak_accepted_unconsumed = 0
    peak_commands = [0] * p.channels
    peak_pages = [0] * p.channels
    peak_slots = [0] * p.banks
    # These are counts of blocked scheduling observations, not elapsed stall time.
    blocks = dict(command_window=0, ingress_reservation=0, page_window=0, bank_slots=0)

    def event(time, kind, value):
        nonlocal sequence
        sequence += 1
        heapq.heappush(events, (time, sequence, kind, value))

    def log(now, kind, value):
        if record_trace:
            trace.append((now, kind, value))

    def start_sense(bank, now):
        nonlocal senses
        if not sensing[bank] and sense_wait[bank]:
            key = sense_wait[bank].popleft()
            sensing[bank] = True
            senses += 1
            log(now, 'sense_start', key)
            event(now + p.sense_us, 'sense_done', key)

    def start_response(channel, now):
        nonlocal response_wire_bytes, reserved, peak_reserved
        if not response_busy[channel] and response_ready[channel]:
            cid = response_ready[channel][0]
            _, _, size, _ = commands[cid]
            if reserved + size > p.ingress_capacity_bytes:
                blocks['ingress_reservation'] += 1
                return
            response_ready[channel].popleft()
            reserved += size
            peak_reserved = max(peak_reserved, reserved)
            wire = size + p.response_header_bytes_per_command + (size // 64) * p.response_header_bytes_per_beat
            response_wire_bytes += wire
            response_busy[channel] = True
            log(now, 'response_start', cid)
            event(now + wire / p.response_wire_bytes_per_us, 'response_done', cid)

    def start_drain(now):
        nonlocal drain_busy
        if not drain_busy and drain_ready:
            cid = drain_ready.popleft()
            size = commands[cid][2]
            drain_busy = True
            log(now, 'drain_start', cid)
            event(now + p.drain_fixed_latency_us + size / p.drain_payload_bytes_per_us, 'drain_done', cid)

    def admit(channel):
        # Reserve bounded frontend groups and future bank slots. This is host
        # admission, not a physical fill; the sense event creates residency.
        # Round-robin across banks, then a second pass for the second buffer.
        while page_count[channel] < p.page_window_per_channel:
            changed = False
            for bank in range(channel, p.banks, p.channels):
                while slots[bank] and pages[slots[bank][0]].accepted == len(pages[slots[bank][0]].commands):
                    slots[bank].popleft()
                if waiting[bank] and len(slots[bank]) < p.bank_slots:
                    key = waiting[bank].popleft()
                    slots[bank].append(key)
                    active[channel].append(key)
                    page_count[channel] += 1
                    peak_pages[channel] = max(peak_pages[channel], page_count[channel])
                    peak_slots[bank] = max(peak_slots[bank], len(slots[bank]))
                    changed = True
                    if page_count[channel] == p.page_window_per_channel:
                        break
                elif waiting[bank]:
                    blocks['bank_slots'] += 1
            if not changed:
                break
        if page_count[channel] == p.page_window_per_channel and any(waiting[b] for b in range(channel, p.banks, p.channels)):
            blocks['page_window'] += 1

    def pump(channel, now):
        nonlocal command_id, issued_count, request_wire_bytes
        admit(channel)
        while active[channel]:
            if credits[channel] >= p.command_credits_per_channel:
                blocks['command_window'] += 1
                return
            if now < next_issue[channel]:
                if wake_time[channel] > next_issue[channel]:
                    wake_time[channel] = next_issue[channel]
                    event(next_issue[channel], 'issue_wake', channel)
                return
            selected = None
            for _ in range(len(active[channel])):
                key = active[channel].popleft()
                group = pages[key]
                active[channel].append(key)
                if group.sent == len(group.commands) or (group.sent and not group.open_complete):
                    continue
                sector, beats = group.commands[group.sent]
                size = beats * 64
                if not group.sent:
                    earlier = list(slots[group.bank])[:list(slots[group.bank]).index(key)]
                    if any(not pages[prior].sent for prior in earlier):
                        continue
                selected = key, sector, size
                break
            if selected is None:
                return
            key, sector, size = selected
            group = pages[key]
            opening = group.sent == 0
            group.sent += 1
            cid = command_id
            command_id += 1
            commands[cid] = (key, sector, size, opening)
            if opening:
                group.opening_id = cid
            credits[channel] += 1
            peak_commands[channel] = max(peak_commands[channel], credits[channel])
            issued_count += 1
            request_wire_bytes += p.request_header_bytes
            arrival = max(now, request_free[channel]) + p.request_header_bytes / p.request_wire_bytes_per_us
            request_free[channel] = arrival
            arrival += p.request_fixed_latency_us
            next_issue[channel] = now + p.command_interval_us
            log(now, 'issue', cid)
            event(arrival, 'request_arrived', cid)

    for channel in range(p.channels):
        pump(channel, 0.0)
    while events:
        now, _, kind, value = heapq.heappop(events)
        if kind == 'issue_wake':
            channel = value
            if now == wake_time[channel]:
                wake_time[channel] = math.inf
                pump(channel, now)
        elif kind == 'request_arrived':
            cid = value
            key, _, _, opening = commands[cid]
            group = pages[key]
            if opening:
                sense_wait[group.bank].append(key)
                start_sense(group.bank, now)
            else:
                assert group.resident and group.open_complete and key in slots[group.bank]
                event(now + p.response_fixed_latency_us, 'response_ready', cid)
        elif kind == 'sense_done':
            key = value
            group = pages[key]
            assert sensing[group.bank] and key in slots[group.bank]
            sensing[group.bank] = False
            group.resident = True
            event(now + p.response_fixed_latency_us, 'response_ready', group.opening_id)
            start_sense(group.bank, now)
        elif kind == 'response_ready':
            cid = value
            channel = pages[commands[cid][0]].bank % p.channels
            response_ready[channel].append(cid)
            start_response(channel, now)
        elif kind == 'response_done':
            cid = value
            key, _, size, opening = commands[cid]
            group = pages[key]
            channel = group.bank % p.channels
            response_busy[channel] = False
            credits[channel] -= 1
            accepted_count += 1
            accepted_bytes += size
            peak_accepted_unconsumed = max(peak_accepted_unconsumed, accepted_bytes - drained_bytes)
            group.accepted += 1
            if opening:
                group.open_complete = True
            log(now, 'response_accept', cid)
            output_complete = now
            if group.accepted == len(group.commands):
                active[channel].remove(key)
                page_count[channel] -= 1
            drain_ready.append(cid)
            start_drain(now)
            start_response(channel, now)
            pump(channel, now)
        elif kind == 'drain_done':
            cid = value
            size = commands.pop(cid)[2]
            drain_busy = False
            drained_bytes += size
            reserved -= size
            assembly_complete = now
            log(now, 'drain_complete', cid)
            start_drain(now)
            # Free RX capacity can unblock a ready response from any channel.
            for channel in range(p.channels):
                start_response(channel, now)
                pump(channel, now)
        else:
            raise AssertionError(kind)
        assert 0 <= accepted_bytes - drained_bytes <= reserved <= p.ingress_capacity_bytes
        assert all(0 <= c <= p.command_credits_per_channel for c in credits)
    expected_commands = sum(len(group.commands) for group in pages.values())
    assert issued_count == accepted_count == expected_commands
    assert accepted_bytes == drained_bytes == expected_payload
    assert senses == len(pages)
    assert not commands and not reserved and not any(credits) and not any(page_count)
    assert not any(waiting) and not any(sense_wait) and not any(response_ready) and not drain_ready
    command_counts = [0] * p.channels
    response_counts = [0] * p.channels
    sense_counts = [0] * p.banks
    for group in pages.values():
        channel = group.bank % p.channels
        command_counts[channel] += len(group.commands)
        response_counts[channel] += sum(beats * 64 + p.response_header_bytes_per_command
                                        + beats * p.response_header_bytes_per_beat
                                        for _, beats in group.commands)
        sense_counts[group.bank] += 1
    bounds = dict(
        bank_sense=max(sense_counts, default=0) * p.sense_us,
        response_wire=max(response_counts, default=0) / p.response_wire_bytes_per_us,
        request_wire=max(command_counts, default=0) * p.request_header_bytes / p.request_wire_bytes_per_us,
        issue_spacing=max(0, max(command_counts, default=0) - 1) * p.command_interval_us,
        final_store=expected_payload / p.drain_payload_bytes_per_us + expected_commands * p.drain_fixed_latency_us,
    )
    lower = max(bounds.values())
    assert assembly_complete + 1e-8 >= lower, (assembly_complete, bounds)
    result = dict(parameters=asdict(p), mapping='explicit supplied bank map' if bank_map is not None else 'legacy logical key%banks; bank%channels',
                  scope='assumed accelerator sector response through bounded RX FIFO and charged writes to retained final sector store; excludes GPU frontend preparation and direct sector scoring',
                  output_accept_complete_us=output_complete, final_sector_ready_us=assembly_complete,
                  pages=len(pages), senses=senses, sector_beats=expected_payload // 64,
                  commands=expected_commands, payload_bytes=expected_payload,
                  request_wire_bytes=request_wire_bytes, response_wire_bytes=response_wire_bytes,
                  final_sector_reserved_bytes=expected_payload, final_sector_retained_bytes=drained_bytes,
                  final_sector_write_bytes=drained_bytes, retained_until='subsequent raw scoring completes',
                  rx_location=p.rx_location, rx_reservation_policy='response-link start to final-store completion',
                  final_reservation_policy='entire immutable sector union reserved before first command',
                  peak_reserved_ingress_bytes=peak_reserved, peak_accepted_unconsumed_bytes=peak_accepted_unconsumed,
                  peak_commands_by_channel=peak_commands, peak_pages_by_channel=peak_pages,
                  peak_bank_slot_reservations=max(peak_slots, default=0), scheduling_block_observations=blocks,
                  resource_lower_components_us=bounds, simple_resource_lower_us=lower, record_trace=trace)
    return result
