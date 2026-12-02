"""Continuous causal queries inside disjoint official-twist time blocks."""


DEFAULT_STRIDES = ((3, 3, 4), (4, 3, 3), (1,), (3, 4, 3), (4,))


def dense_sequences(row,split,context,windows,supervised,*,patterns=DEFAULT_STRIDES):
    if min(windows,supervised)<1 or context<0:
        raise ValueError('Positive dense sampling budgets required')
    if row['demo']!='cloth.example_cloth_twist':
        raise ValueError('This dense sampler is qualified only for official cloth_twist')
    blocks=sorted(row['multirate']['reserved_development_blocks'],key=lambda b:(b['segment'],b['phase_bin']))
    dt=float(row['reference_dt']);result=[];previous={}
    if not patterns or any(not pattern or any(type(stride) is not int or stride<1 for stride in pattern)
                           for pattern in patterns):
        raise ValueError('Dense patterns require nonempty, positive native strides')
    for block in blocks:
        segment,phase=block['segment'],block['phase_bin']
        first=previous.get(segment,0);previous[segment]=block['last']+1
        if row.get('dense_phase') is not None and phase!=row['dense_phase']:continue
        lo,hi=(first,block['first']-1) if split=='training' else (block['first'],block['last'])
        for window in range(windows):
            past=0 if split=='training' and phase==0 and window==0 else context
            pattern=patterns[window%len(patterns)]
            strides=[pattern[i%len(pattern)] for i in range(past+supervised)]
            slack=hi-lo-sum(strides)
            if slack<0:raise ValueError('Dense window exceeds its reserved time block')
            start=lo+round(slack*window/max(1,windows-1));cursor=start;transitions=[]
            for stride in strides:
                endpoint=cursor+stride
                transitions.append(dict(index=cursor,stride=stride,dt=stride*dt,
                    time_start=cursor*dt,time_end=endpoint*dt,native=[dt]*stride))
                cursor=endpoint
            if cursor>hi:raise AssertionError('Training/development boundary crossed')
            result.append(dict(transitions=transitions,context=past,phase=[segment,phase,window],
                reserved_index_interval=[lo,hi]))
    if not result:raise ValueError('No selected official time blocks')
    return result
