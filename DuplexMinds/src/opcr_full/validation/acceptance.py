"""Fail-closed pre-training evidence gate for explicitly gated experiments."""
from opcr_full.paths import read, sha
from opcr_full.config import source_hashes


def validate_acceptance(receipt, cfg, sources):
    expected=cfg['acceptance_gate']['cases']
    if receipt.get('passed') is not True or receipt.get('reviewed_cases') != expected:
        raise ValueError('All fixed regression cases must pass review before training')
    threshold=cfg['acceptance_gate'].get('judge_min_control_agreement')
    if threshold is None:
        if receipt.get('controls_passed') != receipt.get('controls_total') or not receipt.get('controls_total'):
            raise ValueError('Unresolved scoring control failures block training')
    else:
        total=receipt.get('semantic_controls_total',0)
        passed=receipt.get('semantic_controls_passed',0)
        if (not 0 < threshold <= 1 or total <= 0 or not 0 <= passed <= total
                or passed/total < threshold or receipt.get('structural_failures') != []):
            raise ValueError('Structural failure or insufficient answer-judge control agreement')
    if receipt.get('source_hashes') != sources:
        raise ValueError('Training code differs from the accepted implementation; revalidate')
    if receipt.get('training_data_sha256') != cfg['data']['sha256']:
        raise ValueError('Acceptance covers a different training dataset')
    if receipt.get('base_policy_sha256') != cfg['model']['checkpoint_sha256']:
        raise ValueError('Acceptance covers a different initial policy')
    if 'opcr_parameters' in receipt and receipt['opcr_parameters'] != cfg.get('opcr'):
        raise ValueError('Acceptance covers different reward or probe parameters')
    return receipt


def assert_training_gate(cfg):
    gate=cfg.get('acceptance_gate')
    if gate:
        receipt=validate_acceptance(read(gate['path']),cfg,source_hashes())
        for key in ('panel','review'):
            if key in gate and receipt.get(key+'_sha256') != sha(gate[key]):
                raise ValueError('The accepted regression panel or reference review changed')
        if cfg.get('schema_version') == 'opcr_full_training_v1':
            proofs = receipt.get('full_runtime_evidence', {})
            if set(proofs) != {'update', 'resume', 'official_export'}:
                raise ValueError('Full training requires actual update/export/cold-resume evidence')
            for proof in proofs.values():
                if sha(proof['path']) != proof['sha256'] or read(proof['path']).get('passed') is not True:
                    raise ValueError('Full runtime validation evidence is missing or changed')
        return receipt
    return None
