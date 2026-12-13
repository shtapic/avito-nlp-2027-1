"""Original 30 History V2 features, without the experiment runner."""
import math
import re
from avito_candidates import candidates

QUOTE = re.compile(r'цена|цену|пишете|указа|объявлен|ваш|вы сказали|вы говорили|вы просите|по вашей', re.I)
COUNTER = re.compile(r'предлага|готов|могу|дам|заплачу|возьму|заберу|за\s*$', re.I)

def history(row):
    messages = row['payload']
    spans = [candidates(m['text']) for m in messages]
    events = [(i, s.start, s.end, int(m['side']), s.value) for i,m in enumerate(messages) for s in spans[i]]
    # Treat a repeated textual candidate as the same amount, but do not use labels.
    for i,m in enumerate(messages):
        if m['side']:
            continue
        for s in spans[i]:
            at=(i,s.start,s.end)
            before=[e for e in events if (e[0], e[1]) < (i,s.start)]
            after=[e for e in events if (e[0], e[1]) > (i,s.start)]
            same=[e for e in events if e[4] == s.value]
            same_before=[e for e in before if e[4] == s.value]
            f={}
            for role, name in [(0,'buyer'),(1,'seller')]:
                prior=[e for e in before if e[3] == role]
                later=[e for e in after if e[3] == role]
                eqprior=[e for e in same_before if e[3] == role]
                eqlater=[e for e in after if e[3] == role and e[4] == s.value]
                f['hist_'+name+'_prior_n']=len(prior)
                f['hist_'+name+'_after_n']=len(later)
                f['hist_'+name+'_same_before']=len(eqprior)
                f['hist_'+name+'_same_after']=len(eqlater)
                f['hist_'+name+'_same_before_gap']=i-eqprior[-1][0] if eqprior else -1
                f['hist_'+name+'_same_after_gap']=eqlater[0][0]-i if eqlater else -1
                for tag, pool in [('prior', prior), ('last', [e for e in events if e[3] == role])]:
                    v=pool[-1][4] if pool else 0
                    f['hist_'+name+'_'+tag+'_logdiff']=math.log1p(s.value)-math.log1p(v) if v else 0
                    f['hist_'+name+'_'+tag+'_exists']=int(bool(pool))
                    f['hist_'+name+'_'+tag+'_equal']=int(bool(v) and v == s.value)
            f['hist_same_first_seller']=int(bool(same) and same[0][3] == 1)
            f['hist_same_first_buyer']=int(bool(same) and same[0][3] == 0)
            f['hist_same_mentions']=len(same)
            f['hist_seller_first_any']=int(bool(events) and events[0][3] == 1)
            f['hist_quote_context']=int(bool(QUOTE.search(m['text'][max(0,s.start-80):s.end+50])))
            f['hist_counter_context']=int(bool(COUNTER.search(m['text'][max(0,s.start-60):s.start])))
            yield f

