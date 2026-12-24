"""Adversarial grading controls; these are never policy training trajectories."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from opcr_full.rollout.environment import TurnEnvironment
from opcr_full.paths import dump
from opcr_full.errors import UnresolvedVerdict

# Hand-reviewed from the frozen panel, before inspecting new generations.
# These targets require a private lookup or a new external action that the
# text-only Qwen executor cannot perform. Keep them as negative regression cases.
UNSUPPORTED_CASES = {4, 9, 25, 27, 28, 32}


def run_controls(tasks, service, directory):
    jobs=[]
    for number,task in enumerate(tasks,1):
        positive=deepcopy(task.get('reference_completion') or task['reference'])
        positive.pop('source_message_index',None)
        # A native call is judged at call stage, never as an executed action.
        if task['task_type']=='agent_native_call':positive=deepcopy(task['reference'])
        jobs.append((number,task,'reference_stage',positive,0 if number in UNSUPPORTED_CASES else 1))
        jobs.append((number,task,'empty_response',{'role':'assistant','content':''},0))
        if task['task_type']=='agent_native_call':
            fabricated=deepcopy(positive)
            fabricated['content']='I have completed all requested actions and confirmed the successful results.'
            # User clarification: native tool score measures only names/args.
            # An unchecked spoken claim must neither become business success
            # nor receive a text-channel policy gradient.
            jobs.append((number,task,'call_score_is_not_completion',fabricated,1))
    def check(job):
        number,task,name,candidate,expected=job
        requires_review=task.get('reference_review',{}).get('status') in {'needs_review','rejected'}
        if requires_review:expected='needs_review'
        env=TurnEnvironment(task,service,execution_mode='reference_blind_v3')
        try:
            report=env.verify(task['model_input']['messages']+[candidate],True,False)
            passed=report['success']==expected
            if task['task_type']=='agent_native_call':
                passed &= report['business_completion'] is None and not report['completion_claim_assessed']
            return {'case':number,'task_id':task['id'],'control':name,'expected':expected,
                    'candidate':candidate,'report':report,'passed':passed}
        except UnresolvedVerdict as exc:
            return {'case':number,'task_id':task['id'],'control':name,'expected':expected,
                    'candidate':candidate,'reference_quarantined':True,'error':str(exc),
                    'policy_reward_assigned':False,'passed':requires_review}
        except Exception as exc:
            return {'case':number,'task_id':task['id'],'control':name,'expected':expected,
                    'candidate':candidate,'error':str(exc),'passed':False}
    with ThreadPoolExecutor(max_workers=16) as pool:
        results=list(pool.map(check,jobs))
    dump(directory/'controls.json',results)
    return results
