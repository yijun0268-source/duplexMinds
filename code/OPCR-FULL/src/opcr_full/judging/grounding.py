"""Reference-blind evidence gate, separate from answer/GT comparison.

A text generator is not an external executor. Hidden targets cannot establish
that an action happened or that private/current records were actually retrieved.
"""
from copy import deepcopy
import json
from opcr_full.data.schema import model_view
from opcr_full.errors import UnresolvedVerdict


def check_grounding(task, candidate, observations, service, *, visible_history=None):
    prior = model_view(task)['messages']
    visible = visible_history if visible_history is not None else prior
    trusted, current = [], deepcopy(observations)

    def contents(message):
        try:
            value = json.loads(message['content'])
        except (ValueError, TypeError):
            value = {'text': message.get('content', '')}
        return value if isinstance(value, list) else [value]

    for message in prior:
        if message['role'] == 'tool':
            for value in contents(message):
                # Explicit fresh-Qwen provenance remains non-execution even
                # when that message later becomes visible history.
                reasoner = isinstance(value, dict) and (
                    value.get('execution_kind') == 'text_reasoning_only'
                    or value.get('external_action_executed') is False)
                (current if reasoner else trusted).append(value)
    for message in visible[len(prior):]:
        if message['role'] == 'tool':
            for value in contents(message):
                if value not in current:
                    current.append(value)
    payload = {
        'question': task['user_question'],
        # Registration and execution provenance have already been checked by
        # code. Do not ask a judge to guess them from historical tool names.
        'visible_history': [{'role': m['role'], 'content': m.get('content', '')}
                            for m in visible if m['role'] in {'user', 'assistant'}],
        'candidate': deepcopy(candidate),
        'actual_tool_observations': current,
        'trusted_prior_tool_observations': trusted,
        'scope': 'The code supplies prior observations as established input facts. Only new observations can be fresh executor outputs. Assess the candidate claims against these separately labeled sources.',
    }
    result = service.request('grounding', payload)
    verdict = result['verdict']
    if verdict['needs_review']:
        raise UnresolvedVerdict('Evidence grounding needs review', result['request_path'])
    return verdict, result['request_path']
