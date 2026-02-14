from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
POS={'dividend','buyback','bonus','expansion','capacity','order','contract','won','approval','nod','clearance','listing','upgrade','guidance raise','profit','beat','record','surge','de-merger','demerger','spin-off','spin off','ipo','funding','cash flow','ebitda growth'}
NEG={'loss','downgrade','default','debt','pledge','penalty','raid','fraud','exit','resign','probe','investigation','delay','ban','halt','fire','strike','guidance cut','miss','lower','slump','fall','decline','layoff','price cap','tax','litigation'}
KW=re.compile(r'(?i)\\b('+'|'.join(map(re.escape,sorted(POS|NEG,key=len, reverse=True)))+r')\\b')

def tag_keywords(t): return [m.group(0).lower() for m in KW.finditer(t or '')]

def analyze_titles(items):
    a=SentimentIntensityAnalyzer(); enr=[]; all=[]; ph=nh=0
    for it in items:
        title=it.get('title') or ''
        s=a.polarity_scores(title); tags=tag_keywords(title)
        enr.append({**it,'sentiment':s,'tags':tags}); all+=tags
        ph+=sum(1 for t in tags if t in POS); nh+=sum(1 for t in tags if t in NEG)
    avg=0.0 if not enr else sum(x['sentiment']['compound'] for x in enr)/len(enr)
    from collections import Counter
    return {'items':enr,'avg_compound':avg,'pos_hits':ph,'neg_hits':nh,'top_tags':Counter(all).most_common(20)}

def news_recommendation(avg, ph, nh):
    score=avg+0.05*(ph-nh)
    if score>=0.25: return 'Consider (Positive News Bias)','News flow skews positive based on sentiment/keywords.'
    if score<=-0.2: return 'Avoid for now (Negative News Bias)','News flow skews negative based on sentiment/keywords.'
    return 'Neutral / Watchlist','News signals are mixed; wait for clearer catalysts.'
