"""Same ordered optimization windows across one or two GPUs, with a per-rank position limit."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Microbatch:
    start: int
    stop: int
    padded_positions: int

def plan_update(lengths, start, world_size, max_positions=8192):
    """Return rounds of per-rank slices for a single global update (at most 64 decisions)."""
    if world_size not in (1,2) or not 0<len(lengths)<=64 or len(lengths)%world_size:
        raise ValueError("The global window must divide evenly over the participating ranks")
    if any(n<=0 or n>max_positions for n in lengths):
        raise ValueError("A complete decision exceeds the microbatch position budget")
    rounds=[]
    offset=0
    while offset<len(lengths):
        best=None
        remaining=len(lengths)-offset
        for size in range(1,remaining//world_size+1):
            # The second rank's window moves when size grows; an oversized rank-zero
            # block is monotone and is the only safe reason to stop searching early.
            pos0=size*max(lengths[offset:offset+size])
            if pos0>max_positions:
                break
            totals=[pos0]
            if world_size==2:
                totals.append(size*max(lengths[offset+size:offset+2*size]))
            if max(totals)<=max_positions:
                best=[Microbatch(start+offset+rank*size,start+offset+(rank+1)*size,padded)
                      for rank,padded in enumerate(totals)]
        if best is None:
            raise ValueError("No valid complete microbatch")
        rounds.append(tuple(best))
        offset=best[-1].stop-start
    return rounds
