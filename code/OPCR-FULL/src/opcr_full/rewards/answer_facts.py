"""Conservative, deterministic vetoes for explicit answer contradictions.

These checks never award semantic correctness. They cover unambiguous clock
answers, weekday/date contradictions, and stated gaps between two observed
log events. Unsupported linguistic forms are left to the semantic judge.
"""
import re
from datetime import datetime

SMALL=('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen').split()
TENS={20:'twenty',30:'thirty',40:'forty',50:'fifty'}


def words(n):
    if n<20:return SMALL[n]
    return TENS[n//10*10]+(' '+SMALL[n%10] if n%10 else '')


NUMBERS={words(n):n for n in range(60)}
NUMBERS.update({'oh':0})
HOURS='|'.join(sorted((re.escape(words(n)) for n in range(1,24)),key=len,reverse=True))
MINUTES='|'.join(sorted((re.escape(w) for w in NUMBERS),key=len,reverse=True))
DIGITAL=re.compile(r'\b(\d{1,2}):([0-5]\d)\s*([ap]\s*\.?\s*m\.?)?',re.I)
SPOKEN=re.compile(r'\b('+HOURS+r')\s+('+MINUTES+r')\s+([ap]\s*\.?\s*m\.?)\b',re.I)
LED_SPOKEN=re.compile(r'\b(?:at|is|departs at)\s+(?:about\s+|approximately\s+)?('+HOURS+r')\s+('+MINUTES+r')(?:\s+([ap]\s*\.?\s*m\.?))?\b',re.I)
ISO_DATE=re.compile(r'\b\d{4}-\d{2}-\d{2}\b')
STAMP=re.compile(r'\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})\b')
WEEKDAYS='monday tuesday wednesday thursday friday saturday sunday'.split()
WEEKDAY=re.compile(r'\b('+'|'.join(WEEKDAYS)+r')\b',re.I)
GAP=re.compile(r'\b(?:predates|precedes|time (?:difference|gap)|earlier|later)[^.!?]{0,120}?\b(?:by|is|of)\s+(?P<approx>about\s+|approximately\s+|roughly\s+)?(?P<number>\d+(?:\.\d+)?|'+MINUTES+r')\s+(?P<unit>seconds?|minutes?|hours?|days?)\b',re.I)


def normalized(text):
    return re.sub(r'\s+',' ',text.lower().replace('-',' ')).strip()


def minutes(hour,minute,period):
    if not 0<=hour<=23:return set()
    if period:
        period=re.sub('[^apm]','',period.lower())
        value=(hour%12+12*(period=='pm')) if hour<=12 else hour
        return {value*60+minute}
    # A candidate saying just "2:15" may mean either AM or PM. A hard
    # rejection is justified only when neither interpretation matches.
    if 1<=hour<=12:return {(hour%12)*60+minute,(hour%12+12)*60+minute}
    return {hour*60+minute}


def candidate_clocks(text):
    values=set();matches=[]
    for m in DIGITAL.finditer(text):
        v=minutes(int(m[1]),int(m[2]),m[3]);values|=v;matches.append(m[0])
    text=normalized(text)
    for pattern in (SPOKEN,LED_SPOKEN):
        for m in pattern.finditer(text):
            v=minutes(NUMBERS[m[1]],NUMBERS[m[2]],m[3]);values|=v;matches.append(m[0])
    return values,matches


def check_answer_facts(task,candidates):
    result={'passed':True,'checks':[],'mismatches':[],'reference_problem':None}
    if task['task_type']=='agent_native_call':return result
    text=' '.join(m.get('content','') for m in candidates)
    ref=(task.get('reference_completion') or task['reference']).get('content','')
    question=task['user_question']
    asks_clock=bool(re.search(r'\bwhen\b|\bwhat\b.*\btime\b|\blocal departure time\b',question,re.I))
    expected_times=set()
    for m in DIGITAL.finditer(ref):
        if int(m[1])<=23:
            expected_times.update(minutes(int(m[1]),int(m[2]),m[3]) if m[3] else {int(m[1])*60+int(m[2])})
    if asks_clock and len(expected_times)==1:
        values,spans=candidate_clocks(text)
        if values:
            ok=bool(values & expected_times)
            check={'kind':'clock_answer','passed':ok,'candidate_minutes':sorted(values),
                   'reference_minutes':sorted(expected_times),'candidate_spans':spans}
            result['checks'].append(check)
            if not ok:result['mismatches'].append(check)
    dates=set(ISO_DATE.findall(ref)) or set(ISO_DATE.findall(question))
    if len(dates)==1 and (asks_clock or re.search(r'\b(date|day|weekday)\b',question,re.I)):
        try:expected_day=WEEKDAYS[datetime.fromisoformat(next(iter(dates))).weekday()]
        except ValueError:expected_day=None
        ref_days={m[1].lower() for m in WEEKDAY.finditer(ref)}
        if expected_day and ref_days and ref_days!={expected_day}:
            result['reference_problem']='Reference weekday contradicts its calendar date'
        days={m[1].lower() for m in WEEKDAY.finditer(text)}
        if expected_day and len(days)==1:
            ok=days=={expected_day}
            check={'kind':'calendar_weekday','passed':ok,'date':next(iter(dates)),
                   'candidate_weekday':next(iter(days)),'expected_weekday':expected_day}
            result['checks'].append(check)
            if not ok:result['mismatches'].append(check)
    messages=task['model_input']['messages']
    if messages and messages[-1]['role']=='tool' and re.search(r'\b(audit|logs?|events?|permission|changes)\b',question,re.I):
        stamps=set(s for m in messages if m['role']=='tool' for s in STAMP.findall(m.get('content','')))
        if len(stamps)==2:
            parsed=[datetime.fromisoformat(s.replace('Z','+00:00')) for s in stamps]
            actual=abs((parsed[0]-parsed[1]).total_seconds())
            for match in GAP.finditer(normalized(text)):
                n=match['number'];value=float(n) if n[0].isdigit() else NUMBERS[n]
                scale={'second':1,'minute':60,'hour':3600,'day':86400}[match['unit'].rstrip('s').lower()]
                claimed=value*scale;tolerance=scale/2 if match['approx'] else 1
                ok=abs(claimed-actual)<=tolerance
                check={'kind':'observed_log_event_interval','passed':ok,'candidate_span':match[0],
                       'claimed_seconds':claimed,'observed_seconds':actual,'source_timestamps':sorted(stamps)}
                result['checks'].append(check)
                if not ok:result['mismatches'].append(check)
    result['passed']=not result['mismatches']
    return result
