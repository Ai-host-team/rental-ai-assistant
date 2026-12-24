"""Локальный прогон трёх классификаторов и экспериментального маршрута.

Пример:
    python scripts/predict.py "В номере нет горячей воды"
    python scripts/predict.py --instruction "Где парковка?" --property-type hotel --guest-stage before

Модели читаются из configs/active_models.json. Сеть и внешние системы не используются.
Если модель не загрузилась или упала, скрипт завершается с ненулевым кодом и не
печатает успешное выполнение действия.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.contracts import GuestRequest  # noqa: E402
from src.ml.service import CONFIG_PATH, MLService, ModelUnavailable  # noqa: E402


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description='Экспериментальный инференс AI-консьержа')
    cli.add_argument('text', nargs='?', help='Текст обращения гостя')
    cli.add_argument('--instruction', default=None)
    cli.add_argument('--previous-dialogue', default='')
    cli.add_argument('--policy-context', default='')
    cli.add_argument('--property-type', default=None)
    cli.add_argument('--guest-stage', default=None)
    cli.add_argument('--property-id', default=None)
    cli.add_argument('--config', type=Path, default=CONFIG_PATH)
    return cli


def build_request(args) -> GuestRequest:
    instruction = args.instruction if args.instruction is not None else args.text
    if instruction is None:
        raise ValueError('Передайте текст обращения')
    return GuestRequest(
        instruction=instruction,
        previous_dialogue=args.previous_dialogue,
        policy_context=args.policy_context,
        property_type=args.property_type,
        guest_stage=args.guest_stage,
        property_id=args.property_id,
    )


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        request = build_request(args)
    except (TypeError, ValueError) as exc:
        print(json.dumps({
            'error': {'type': type(exc).__name__, 'message': str(exc)},
            'execution_status': 'not_executed',
            'experimental_only': True,
        }, ensure_ascii=False, indent=2))
        return 2
    try:
        service = MLService.load(args.config)
    except ModelUnavailable as exc:
        print(json.dumps({
            'error': {'type': 'ModelUnavailable', 'message': str(exc)},
            'execution_status': 'not_executed',
            'experimental_only': True,
        }, ensure_ascii=False, indent=2))
        return 1
    result = service.predict(request)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get('error') or result['routing']['execution_status'] != 'not_executed':
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
