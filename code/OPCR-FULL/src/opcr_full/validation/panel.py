"""Apply explicit, human-reviewed reference quality metadata to a frozen panel."""
from opcr_full.paths import read

REVIEW='code/OPCR/validation/regression50/data_review.json'


def apply_reference_reviews(tasks):
    manifest=read(REVIEW)
    reviews=manifest['tasks']
    unknown=set(reviews)-{t['id'] for t in tasks}
    if unknown:raise ValueError('Review refers to tasks outside the frozen panel')
    for task in tasks:
        if task['id'] in manifest.get('single_turn_knowledge_task_ids',[]):
            task['single_turn_knowledge']=True
        if task['id'] in reviews:
            task['reference_review']={**reviews[task['id']],'review_path':REVIEW}
    return tasks
