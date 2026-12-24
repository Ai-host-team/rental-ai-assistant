"""Load frozen Refined splits; validate against the original split manifest."""
from itertools import combinations
from pathlib import Path

import pandas as pd

from .contracts import GuestRequest

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_COLUMNS = (
    'request_id', 'instruction', 'intent', 'category', 'property_type', 'property_id',
    'guest_stage', 'previous_dialogue', 'policy_context', 'has_typos', 'needs_escalation',
    'priority', 'triage_action', 'language',
)
INTENTS = frozenset(['access_problem', 'accessibility_request', 'add_night', 'additional_towels', 'air_conditioning_problem', 'appliance_problem', 'billing_dispute', 'book_hotel', 'book_parking_space', 'booking_dispute', 'bring_pets', 'cancel_hotel_reservation', 'cancellation_fees', 'change_hotel_reservation', 'check_hotel_facilities', 'check_hotel_offers', 'check_hotel_prices', 'check_hotel_reservation', 'check_in', 'check_menu', 'check_out', 'child_facilities', 'cleaning_problem', 'cleaning_request', 'customer_service', 'delivery_access', 'early_check_in_request', 'extra_guests', 'file_complaint', 'get_refund', 'heating_problem', 'host_event', 'human_agent', 'invoices', 'kitchen_usage', 'late_check_out_request', 'laundry_information', 'leave_review', 'linen_request', 'local_recommendation', 'lost_key', 'lost_property', 'medical_emergency', 'noise_complaint', 'parking_information', 'parking_problem', 'pest_complaint', 'pet_issue', 'power_outage', 'quiet_hours', 'room_change_request', 'safety_incident', 'shuttle_service', 'smell_complaint', 'smoking_rules', 'store_luggage', 'trash_disposal', 'visitor_rules', 'water_problem', 'wifi_info', 'wifi_problem'])
ALLOWED = {
    'intent': INTENTS,
    'property_type': {'hotel', 'apartment', 'guesthouse'},
    'guest_stage': {'before', 'during', 'after'},
    'priority': {'low', 'medium', 'high', 'critical'},
    'has_typos': {'0', '1'},
    'needs_escalation': {'0', '1'},
    'language': {'ru'},
    'triage_action': {'answer_from_kb','authorized_action','clarify','create_staff_ticket','emergency_protocol','guide','guided_first_steps','handoff_maintenance','handoff_staff','transfer_to_staff','urgent_handoff'},
}
TARGETS = {'intent': 'intent', 'escalation': 'needs_escalation', 'priority': 'priority'}
PREFIXES = {'intent': 'intent', 'escalation': 'escalation', 'priority': 'triage'}
SPLITS = ('train', 'validation', 'test')

OPTIONAL_ORIGINAL = {'property_id','guest_stage','previous_dialogue','policy_context','has_typos','priority'}


def _task(task):
    if task not in TARGETS:
        raise ValueError(f'Unknown task: {task}')
    return PREFIXES[task]


def read_csv(path):
    # Preserve source strings, leading zeros, and real empty strings in historical views.
    return pd.read_csv(path, sep=';', encoding='utf-8-sig', dtype=str, keep_default_na=False)


def validate_schema(df):
    if tuple(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f'Invalid schema: expected {EXPECTED_COLUMNS}; got {tuple(df.columns)}')
    if df.empty:
        raise ValueError('Empty split')


def validate_frame(df, task, *, original=False):
    _task(task)
    validate_schema(df)
    optional = OPTIONAL_ORIGINAL - {TARGETS[task]} if original else set()
    for col in EXPECTED_COLUMNS:
        s = df[col]
        if s.isna().any():
            raise ValueError(f'NaN in {col}')
        blank = s.astype(str).str.strip().eq('')
        if col not in optional and blank.any():
            raise ValueError(f'Blank field: {col}')
        if col in ALLOWED:
            invalid = set(s.astype(str)) - ALLOWED[col] - ({''} if col in optional else set())
            if invalid:
                raise ValueError(f'Invalid {col} labels: {sorted(invalid)}')
    if df.request_id.duplicated().any():
        raise ValueError('Duplicate request_id')


def load_manifest(root=ROOT):
    m = read_csv(Path(root) / 'qa/split_manifest.csv')
    if set(m.columns) != {'request_id','task','split','group_id'} or m.empty:
        raise ValueError('Invalid split manifest schema')
    if m.apply(lambda s: s.str.strip().eq('')).any().any():
        raise ValueError('Blank field in split manifest')
    if not set(m.split) <= set(SPLITS) or not set(m.task) <= set(PREFIXES.values()):
        raise ValueError('Invalid manifest task or split')
    if m.duplicated(['task','request_id']).any():
        raise ValueError('Duplicate task/request_id in manifest')
    return m


def validate_splits(splits, manifest, task, *, original=False, variant='curated'):
    prefix = _task(task)
    if set(splits) != set(SPLITS):
        raise ValueError('Expected train, validation, test')
    m = manifest[manifest.task == prefix]
    if m.empty or m.request_id.duplicated().any():
        raise ValueError('Missing or ambiguous task manifest')
    if m.groupby('group_id').split.nunique().gt(1).any():
        raise ValueError('Group leakage in manifest')
    ids, groups = {}, {}
    for name in SPLITS:
        df = splits[name]
        validate_frame(df, task, original=original)
        ids[name] = set(df.request_id)
        part = m[m.split == name].set_index('request_id')
        if not ids[name] <= set(part.index):
            raise ValueError(f'{name}: IDs missing or assigned to wrong split in manifest')
        # Curated training is a subset of the full training manifest.
        if (name != 'train' or task == 'intent' or variant == 'full') and ids[name] != set(part.index):
            raise ValueError(f'{name}: missing IDs from frozen split')
        groups[name] = set(part.loc[list(ids[name]), 'group_id'])
    for a,b in combinations(SPLITS,2):
        if ids[a] & ids[b] or groups[a] & groups[b]:
            raise ValueError(f'ID/group leakage: {a} vs {b}')
    if set(splits['train'][TARGETS[task]]) != ALLOWED[TARGETS[task]]:
        raise ValueError('Training split does not cover all target classes')


def _original_view(root, splits, prefix):
    """Replace original core rows by their historical inputs; leave added rows unchanged."""
    result = {}
    task = 'priority' if prefix == 'triage' else prefix
    for name, df in splits.items():
        orig = read_csv(root / f'qa/original_{prefix}_{name}.csv')
        validate_frame(orig, task, original=True)
        if not set(orig.request_id) <= set(df.request_id):
            raise ValueError(f'Original {name} IDs not in frozen split')
        if name != 'train' and set(orig.request_id) != set(df.request_id):
            raise ValueError(f'Original {name} membership differs')
        target = TARGETS[task]
        base = df.set_index('request_id', drop=False).copy()
        old = orig.set_index('request_id', drop=False)
        for c in ('instruction', target):
            if not base.loc[old.index,c].equals(old[c]):
                raise ValueError(f'Original {name} {c} differs from frozen split')
        base.loc[old.index, list(EXPECTED_COLUMNS)] = old[list(EXPECTED_COLUMNS)]
        # Match historical group_cv.py: original rows first, then added rows.
        order = list(old.index) + [rid for rid in base.index if rid not in old.index]
        result[name] = base.loc[order].reset_index(drop=True)
    return result


def load_splits(task: str, root=ROOT, *, variant='curated', view='complete') -> dict[str,pd.DataFrame]:
    """Default returns complete CSVs. view='original' for historical curated triage inputs.

    Binary columns are nullable Int8; original view may have missing optional values.
    Only use the original view for curated escalation/priority, not for Intent.
    """
    prefix = _task(task)
    root = Path(root)
    if variant not in ('curated','full') or view not in ('complete','original'):
        raise ValueError('Invalid variant or view')
    if view == 'original' and (task == 'intent' or variant != 'curated'):
        raise ValueError('original view is supported for curated escalation/priority only')
    splits = {}
    for name in SPLITS:
        suffix = 'curated_train' if task != 'intent' and name == 'train' and variant == 'curated' else name
        splits[name] = read_csv(root / f'data/processed/{prefix}_{suffix}.csv')
    m = load_manifest(root)
    validate_splits(splits,m,task,variant=variant)
    if view == 'original':
        splits = _original_view(root,splits,prefix)
        validate_splits(splits,m,task,original=True,variant=variant)
    for df in splits.values():
        for c in ('has_typos','needs_escalation'):
            df[c] = pd.to_numeric(df[c].replace('',pd.NA)).astype('Int8')
    return splits


def groups_for(df, task, root=ROOT):
    """Group array aligned to DataFrame row order, for Group CV; never a feature."""
    m = load_manifest(root)
    mapping = m[m.task == _task(task)].set_index('request_id').group_id
    groups = df.request_id.map(mapping)
    if groups.isna().any():
        raise ValueError('Unknown request_id in group mapping')
    return groups


def row_to_request(row):
    """Convert a CSV row into an inference request, without labels/QA identifiers."""
    def value(name, default):
        x = row.get(name, default)
        return default if pd.isna(x) or x == '' else x
    return GuestRequest(instruction=row['instruction'],
        previous_dialogue=value('previous_dialogue',''), policy_context=value('policy_context',''),
        property_type=value('property_type',None), guest_stage=value('guest_stage',None),
        property_id=value('property_id',None), language=value('language','ru'))
