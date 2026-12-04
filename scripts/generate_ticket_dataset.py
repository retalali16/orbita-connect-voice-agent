"""Generate the SYNTHETIC historical tickets dataset (deterministic; seed and anchor date fixed).

    python -m scripts.generate_ticket_dataset            # writes data/seed/historical_tickets/

Business: the fictional telecom operator of ``data/seed/policies`` (home internet packages,
postpaid lines, devices). Ticket text is Arabic; every figure written into a ticket either comes
from the policy the ticket references (e.g. "50 جنيه غرامة تأخير" from POL-BIL-002) or is a
ticket-specific value recorded in ``facts`` (hours of outage, remaining contract months...), and
derived values are computed with the policy rules (outage credit = full 24 h periods x price/30;
early termination fee = EGP 50 x remaining months, max EGP 500). ``tests/unit/test_seed_datasets.py``
re-checks both.

Schema (app/database/models.py):

* ``customers.jsonl`` -> table ``customers``; ``phone_hash`` is computed at import time from
  ``synthetic_test_phone`` (country code +999, never a real subscriber) with the app's pepper.
* ``calls.jsonl`` -> table ``calls`` (tickets reference ``calls.id``).
* ``tickets.jsonl`` -> table ``tickets``; ``issue_fingerprint`` uses the application's function;
  agent actions + resolution are folded into ``tickets.notes`` (one line each, newest last).

Every identifier is prefixed ``SYN-`` and every record carries ``"synthetic": true``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.database.repositories.calls import mask_phone  # noqa: E402
from app.database.repositories.tickets import (  # noqa: E402
    TICKET_CATEGORIES,
    TICKET_PRIORITIES,
    TICKET_STATUSES,
    issue_fingerprint,
)

OUT = ROOT / "data" / "seed" / "historical_tickets"
SEED = 20261101
ANCHOR = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
DATASET_VERSION = "2.0.0"
NOTICE = "SYNTHETIC DEMO DATA - fictional customers and tickets of a fictional telecom operator, not real records"

FIRST_NAMES = [
    "منى",
    "عمر",
    "سلمى",
    "كريم",
    "نور",
    "هاني",
    "دينا",
    "طارق",
    "ياسمين",
    "شريف",
    "ليلى",
    "عمرو",
    "رنا",
    "مصطفى",
    "هبة",
    "يوسف",
    "مريم",
    "أحمد",
    "فريدة",
    "زياد",
    "آية",
    "حسام",
    "ندى",
    "خالد",
    "ريم",
    "إسلام",
    "هاجر",
    "محمود",
    "إنجي",
    "سامح",
]
# Home internet packages (POL-PKG-001): name, quota GB, speed Mbps, monthly price EGP
PACKAGES = [("Home 140", 140, 30, 260), ("Home 250", 250, 50, 420), ("Home 400", 400, 70, 610)]
# Devices (POL-PKG-003): Arabic name, family (warranty POL-WAR-001: accessories 6 months, others 12)
DEVICES = [
    ("موبايل", "phone"),
    ("لابتوب", "laptop"),
    ("تابلت", "tablet"),
    ("راوتر واي فاي 6", "router"),
    ("سماعة بلوتوث", "accessory"),
    ("شاحن سريع", "accessory"),
    ("ساعة ذكية", "accessory"),
]
CITIES = ["القاهرة", "الجيزة", "الإسكندرية", "المنصورة", "أسيوط", "طنطا", "الغردقة", "بورسعيد"]
MONTHS_AR = [
    "يناير",
    "فبراير",
    "مارس",
    "أبريل",
    "مايو",
    "يونيو",
    "يوليو",
    "أغسطس",
    "سبتمبر",
    "أكتوبر",
    "نوفمبر",
    "ديسمبر",
]
CHANNELS = ["phone", "phone", "phone", "app_chat", "store"]
ALL_DEVICES = ("phone", "laptop", "tablet", "router", "accessory")


@dataclass(frozen=True)
class Scenario:
    key: str
    category: str
    team: str
    policies: tuple[str, ...]
    subject: str
    summary: str  # tickets.summary - Arabic, compared by match_ticket
    request: str
    actions: tuple[str, ...]
    resolution: str
    priority: str = "normal"
    escalated: bool = False
    device_families: tuple[str, ...] = ()  # non-empty -> a device ticket (has an order number)
    derive: Callable[[random.Random, dict[str, Any]], None] | None = None


def _outage(rng: random.Random, s: dict[str, Any]) -> None:
    s["hours"] = rng.randint(5, 100)  # an outage is >= 4 continuous hours (POL-OUT-001)
    days = s["hours"] // 24  # only full 24 h periods are compensated (POL-OUT-002)
    s["comp_days"] = days
    s["comp_amount"] = round(s["price"] / 30 * days, 2)
    s["comp_text"] = (
        "الخدمة رجعت؛ الانقطاع أقل من 24 ساعة فمفيش تعويض حسب POL-OUT-002."
        if days == 0
        else f"الخدمة رجعت وتم إضافة تعويض {days} يوم من سعر الباقة ({s['comp_amount']} جنيه) "
        "على الفاتورة الجاية حسب POL-OUT-002."
    )


def _slow(rng: random.Random, s: dict[str, Any]) -> None:
    s["measured"] = max(1, int(s["speed"] * rng.uniform(0.15, 0.45)))  # below 50 % (POL-TEC-002)


def _addon(rng: random.Random, s: dict[str, Any]) -> None:
    s["addon"] = rng.choice(["25 جيجا بـ 60 جنيه", "50 جيجا بـ 110 جنيه"])  # POL-PRC-003


def _set_package(s: dict[str, Any], index: int) -> None:
    """Current package and its quota / speed / price always come from the same PACKAGES row."""
    s["package"], s["quota"], s["speed"], s["price"] = PACKAGES[index]


def _upgrade(rng: random.Random, s: dict[str, Any]) -> None:
    i = rng.randrange(len(PACKAGES) - 1)
    _set_package(s, i)
    s["new_package"] = PACKAGES[rng.randrange(i + 1, len(PACKAGES))][0]


def _downgrade(rng: random.Random, s: dict[str, Any]) -> None:
    i = rng.randrange(1, len(PACKAGES))
    _set_package(s, i)
    s["new_package"] = PACKAGES[rng.randrange(0, i)][0]


def _dispute(rng: random.Random, s: dict[str, Any]) -> None:
    s["addon_price"] = rng.choice([60, 110])  # add-on prices of POL-PRC-003
    s["accepted"] = rng.random() < 0.6
    s["dispute_result"] = (
        f"تم قبول الاعتراض وإضافة {s['addon_price']} جنيه رصيد على الفاتورة الجاية حسب POL-REF-002."
        if s["accepted"]
        else "تم رفض الاعتراض: الجيجات الإضافية اتطلبت من الأبلكيشن وطلب الشراء مسجل."
    )


def _etf(rng: random.Random, s: dict[str, Any]) -> None:
    s["months_left"] = rng.randint(1, 11)
    s["etf"] = min(50 * s["months_left"], 500)  # POL-CAN-002


def _cooling(rng: random.Random, s: dict[str, Any]) -> None:
    s["days"] = rng.randint(2, 13)  # within the 14-day cooling-off period
    s["usage"] = rng.randint(1, 9)
    s["cooling_result"] = (
        "تم الإلغاء واسترداد اشتراك أول شهر لأن الاستهلاك 5 جيجا أو أقل؛ رسوم التركيب 150 جنيه لا تسترد."
        if s["usage"] <= 5
        else "تم الإلغاء واسترداد الأيام الباقية بس لأن الاستهلاك أكتر من 5 جيجا؛ رسوم التركيب 150 جنيه لا تسترد."
    )


def _install_delay(rng: random.Random, s: dict[str, Any]) -> None:
    s["days"] = rng.randint(8, 14)  # more than the 7 business days of POL-INS-001


def _late_refund(rng: random.Random, s: dict[str, Any]) -> None:
    s["days"] = rng.randint(14, 20)  # beyond 10 business days + 3 (POL-REF-001 / POL-REF-003)


def _early_defect(rng: random.Random, s: dict[str, Any]) -> None:
    s["days"] = rng.randint(1, 13)  # within 14 calendar days (POL-WAR-002)


def _warranty(rng: random.Random, s: dict[str, Any]) -> None:
    s["months"] = rng.randint(2, 11)  # inside the 12-month warranty of phones/laptops/tablets


SCENARIOS = [
    Scenario(
        "internet_outage",
        "technical",
        "technical",
        ("POL-OUT-001", "POL-OUT-002", "POL-TEC-001"),
        "النت قاطع",
        "النت المنزلي قاطع تمامًا من {hours} ساعة على باقة {package}",
        "العميل عايز النت يرجع ويعرف هيتعوض ولا لأ.",
        (
            "تم عمل خطوات الفحص: إعادة تشغيل الراوتر 30 ثانية ولمبة Internet حمرا.",
            "تم فتح تذكرة عطل؛ زيارة فني خلال 48 ساعة حسب POL-OUT-001.",
            "الفني أكد إن العطل في الشبكة الخارجية وتم الإصلاح.",
        ),
        "{comp_text}",
        derive=_outage,
    ),
    Scenario(
        "slow_speed",
        "technical",
        "technical",
        ("POL-TEC-002", "POL-PKG-001"),
        "النت بطيء",
        "سرعة النت بطيئة على باقة {package}: القياس {measured} ميجا بدل {speed} ميجا",
        "العميل عايز السرعة ترجع زي الباقة.",
        (
            "تم التأكد إن الباقة لسه فيها جيجات والسرعة مش 256 كيلوبت.",
            "العميل عمل 3 اختبارات بالكابل في يومين مختلفين وكلها أقل من 50 في المية من سرعة الباقة.",
            "زيارة فني خلال 48 ساعة؛ تم تغيير كابل الخط.",
        ),
        "السرعة رجعت طبيعية بعد زيارة الفني.",
        derive=_slow,
    ),
    Scenario(
        "quota_exhausted",
        "technical",
        "technical",
        ("POL-PKG-001", "POL-PRC-003", "POL-SUB-001"),
        "الباقة خلصت قبل آخر الشهر",
        "النت بقى بطيء جدًا بعد ما باقة {package} خلصت قبل آخر الشهر",
        "العميل عايز يرجع السرعة لحد آخر الشهر.",
        (
            "تم التأكد إن الباقة خلصت والسرعة 256 كيلوبت حسب POL-PKG-001.",
            "تم شرح الجيجات الإضافية والتجديد المبكر (POL-SUB-001).",
            "العميل اشترى {addon}.",
        ),
        "السرعة رجعت بعد شراء {addon}.",
        derive=_addon,
    ),
    Scenario(
        "router_faulty",
        "technical",
        "technical",
        ("POL-RTR-001", "POL-TEC-001"),
        "الراوتر بايظ",
        "الراوتر بيفصل وبيعيد التشغيل لوحده على باقة {package}",
        "العميل عايز راوتر بديل.",
        (
            "تم عمل إعادة تشغيل 30 ثانية واختبار بالكابل؛ المشكلة في الراوتر نفسه.",
            "تم طلب راوتر بديل مجاني خلال 3 أيام عمل حسب POL-RTR-001.",
            "تم تسليم الراوتر البديل.",
        ),
        "تم استبدال الراوتر مجانًا.",
    ),
    Scenario(
        "plan_upgrade",
        "account",
        "accounts",
        ("POL-SUB-002", "POL-PKG-001"),
        "ترقية الباقة",
        "طلب ترقية الباقة من {package} إلى {new_package}",
        "العميل عايز سرعة وجيجات أكتر.",
        (
            "تم توضيح إن الترقية فورية وفرق السعر بيتحسب على الأيام الباقية من الشهر.",
            "تم تنفيذ الترقية؛ أول تغيير في الشهر مجاني.",
        ),
        "تم تفعيل باقة {new_package} وفرق السعر هيظهر على الفاتورة الجاية.",
        derive=_upgrade,
    ),
    Scenario(
        "plan_downgrade",
        "account",
        "accounts",
        ("POL-SUB-002", "POL-PKG-001"),
        "تنزيل الباقة",
        "طلب تنزيل الباقة من {package} إلى {new_package}",
        "العميل عايز يقلل الفاتورة.",
        ("تم توضيح إن النزول لباقة أقل بيبدأ من أول الشهر الجاي.",),
        "تم جدولة باقة {new_package} من أول الشهر الجاي.",
        derive=_downgrade,
    ),
    Scenario(
        "invoice_dispute",
        "billing",
        "billing",
        ("POL-BIL-003", "POL-REF-002", "POL-PRC-003"),
        "اعتراض على الفاتورة",
        "اعتراض على فاتورة شهر {month} فيها جيجات إضافية بمبلغ {addon_price} جنيه العميل ما طلبهاش",
        "العميل عايز المبلغ يتشال من الفاتورة.",
        (
            "تم فتح اعتراض خلال 30 يوم من تاريخ الفاتورة.",
            "تم توضيح إن الجزء غير المعترض عليه لازم يتدفع في ميعاده.",
            "فريق الفواتير راجع الاعتراض خلال 10 أيام عمل.",
        ),
        "{dispute_result}",
        derive=_dispute,
    ),
    Scenario(
        "late_payment_suspension",
        "billing",
        "billing",
        ("POL-BIL-002",),
        "الخدمة اتوقفت بسبب الفاتورة",
        "الخدمة اتوقفت لعدم دفع فاتورة باقة {package} وعليها غرامة تأخير",
        "العميل عايز الخدمة ترجع.",
        (
            "تم توضيح غرامة التأخير 50 جنيه يوم 16 والإيقاف يوم 25.",
            "العميل دفع الفاتورة؛ الخدمة بترجع خلال 24 ساعة.",
            "تم إضافة رسوم إعادة التشغيل 50 جنيه على الفاتورة الجاية.",
        ),
        "الخدمة رجعت بعد الدفع.",
    ),
    Scenario(
        "payment_failed",
        "billing",
        "billing",
        ("POL-PAY-002",),
        "فشل الدفع والمبلغ متعلق",
        "الدفع بالكارت فشل لفاتورة شهر {month} ومبلغ {price} جنيه اتخصم ولسه متعلق",
        "العميل عايز المبلغ المتعلق يرجع.",
        (
            "تم توضيح إن البنك بيفك المبلغ خلال 3 إلى 7 أيام عمل.",
            "المبلغ لسه متعلق بعد 7 أيام عمل؛ تم طلب خطاب تأكيد دفع خلال 2 يوم عمل.",
            "البنك فك المبلغ والعميل دفع الفاتورة.",
        ),
        "تم فك المبلغ المتعلق ودفع الفاتورة.",
    ),
    Scenario(
        "duplicate_charge",
        "billing",
        "billing",
        ("POL-REX-001",),
        "خصم مكرر على الفاتورة",
        "الكارت اتخصم مرتين على فاتورة شهر {month} بمبلغ {price} جنيه",
        "العميل عايز يسترد المبلغ المكرر.",
        (
            "فريق المدفوعات أكد الخصم المكرر خلال 2 يوم عمل.",
            "تم إصدار استرداد المبلغ المكرر على الكارت خلال 5 أيام عمل.",
        ),
        "تم استرداد المبلغ المكرر {price} جنيه.",
        priority="high",
    ),
    Scenario(
        "cancellation_etf",
        "cancellation",
        "billing",
        ("POL-CAN-001", "POL-CAN-002", "POL-RTR-002"),
        "إلغاء النت المنزلي",
        "العميل عايز يلغي النت المنزلي وفاضل {months_left} شهر في العقد",
        "العميل عايز يعرف هيدفع كام ويلغي.",
        (
            "تم توضيح إن الإلغاء بيبدأ من نهاية الشهر الحالي.",
            "رسوم إنهاء مبكر {etf} جنيه ({months_left} شهر متبقي × 50 جنيه وبحد أقصى 500 جنيه).",
            "تم توضيح إن الراوتر لازم يرجع خلال 14 يوم من الإلغاء.",
        ),
        "تم تنفيذ الإلغاء واستلام الراوتر في الميعاد.",
        derive=_etf,
    ),
    Scenario(
        "cooling_off_cancellation",
        "cancellation",
        "billing",
        ("POL-CAN-003",),
        "إلغاء اشتراك جديد",
        "العميل اشترك من {days} يوم وعايز يلغي ويسترد الفلوس",
        "العميل عايز يلغي ويسترد اللي دفعه.",
        ("تم التأكد إن الطلب خلال 14 يوم من التفعيل؛ مفيش رسوم إنهاء مبكر.", "إجمالي الاستهلاك {usage} جيجا."),
        "{cooling_result}",
        derive=_cooling,
    ),
    Scenario(
        "relocation",
        "account",
        "accounts",
        ("POL-MOV-001", "POL-PKG-004"),
        "نقل النت لعنوان جديد",
        "نقل النت المنزلي لعنوان جديد في {city}",
        "العميل عايز ينقل الخدمة للشقة الجديدة.",
        ("تم التأكد إن العنوان الجديد متغطي.", "رسوم النقل 150 جنيه والتنفيذ خلال 10 أيام عمل."),
        "تم نقل الخدمة للعنوان الجديد.",
    ),
    Scenario(
        "installation_delay",
        "technical",
        "technical",
        ("POL-INS-001",),
        "تأخير تفعيل النت الجديد",
        "النت الجديد ما اتفعلش بعد {days} يوم عمل من الطلب",
        "العميل عايز التفعيل يتم.",
        (
            "التفعيل اتأخر عن 7 أيام عمل؛ تم رفع أولوية التذكرة.",
            "تم إلغاء رسوم التركيب 150 جنيه بسبب التأخير حسب POL-INS-001.",
        ),
        "تم التركيب والتفعيل.",
        priority="high",
        derive=_install_delay,
    ),
    Scenario(
        "technician_no_show",
        "complaint",
        "complaints",
        ("POL-APT-002", "POL-CMP-001"),
        "الفني ما جاش",
        "الفني ما جاش في معاد الزيارة المحجوز لعطل النت",
        "العميل عايز ميعاد جديد وتوضيح.",
        (
            "تم تسجيل الشكوى؛ المتخصص هيتواصل خلال 2 يوم عمل.",
            "تم إلغاء رسوم الزيارة الجديدة وإضافة 50 جنيه رصيد على الفاتورة الجاية.",
            "الزيارة الجديدة تمت.",
        ),
        "تمت الزيارة في المعاد الجديد.",
    ),
    Scenario(
        "sim_replacement",
        "account",
        "accounts",
        ("POL-ACC-001",),
        "الشريحة ضاعت",
        "الشريحة ضاعت والعميل عايز يوقف الخط ويطلع شريحة جديدة",
        "العميل عايز يوقف الشريحة القديمة ويطلع بدل فاقد.",
        (
            "تم إيقاف الشريحة فورًا بعد التحقق من الهوية.",
            "تم توضيح إن الشريحة الجديدة من الفرع بالبطاقة ورسومها 30 جنيه.",
        ),
        "العميل استلم شريحة جديدة من الفرع.",
    ),
    Scenario(
        "ownership_transfer",
        "account",
        "accounts",
        ("POL-ACC-002",),
        "نقل ملكية الخط",
        "العميل عايز ينقل ملكية الخط لحد من عيلته",
        "العميل عايز ينقل الخط باسم شخص تاني.",
        ("تم توضيح إن الطرفين لازم يروحوا الفرع بالبطاقات ورسوم النقل 50 جنيه.",),
        "تم نقل الملكية في الفرع.",
    ),
    Scenario(
        "device_refund_delay",
        "billing",
        "finance",
        ("POL-REF-001", "POL-REF-003"),
        "استرداد مبلغ جهاز مرتجع لم يصل",
        "استرداد فلوس {product} المرتجع للطلب {order} لم يصل على الكارت بعد {days} يوم عمل",
        "العميل عايز يسترد مبلغ {amount} جنيه.",
        (
            "تم التحقق من الطلب {order}؛ المرتجع اتقبل في الفحص.",
            "تم توضيح مدة الاسترداد على الكارت من 7 إلى 10 أيام عمل.",
            "الاسترداد متأخر أكتر من 3 أيام عمل بعد أقصى مدة؛ تم التصعيد لفريق الحسابات.",
            "فريق الحسابات بعت رقم ARN للعميل خلال 2 يوم عمل.",
        ),
        "تم تأكيد وصول استرداد {amount} جنيه.",
        derive=_late_refund,
        device_families=ALL_DEVICES,
    ),
    Scenario(
        "device_defect",
        "technical",
        "technical",
        ("POL-WAR-002",),
        "جهاز جديد عطل",
        "{product} الجديد من الطلب {order} عطل بعد {days} يوم من الاستلام",
        "العميل عايز استبدال.",
        ("تم فحص أساسي وتأكيد العطل.", "العميل اختار استبدال؛ الاستلام مجاني ومن غير رسوم إعادة تخزين."),
        "تم استبدال {product}.",
        derive=_early_defect,
        device_families=ALL_DEVICES,
    ),
    Scenario(
        "device_warranty",
        "technical",
        "technical",
        ("POL-WAR-001",),
        "صيانة ضمان",
        "{product} من الطلب {order} فيه عطل بعد {months} شهر من الشراء",
        "العميل عايز يصلح الجهاز في الضمان.",
        (
            "تم التأكد إن الجهاز في فترة الضمان 12 شهر.",
            "الجهاز اتبعت لمركز الصيانة؛ التصليح خلال 15 يوم عمل.",
            "التصليح عدى 15 يوم عمل؛ تم التصعيد لمدير مركز الصيانة.",
        ),
        "تم تصليح الجهاز وتسليمه.",
        derive=_warranty,
        device_families=("phone", "laptop", "tablet"),
    ),
    Scenario(
        "device_delivery_delay",
        "delivery",
        "logistics",
        ("POL-DLV-001", "POL-DLV-003"),
        "تأخير توصيل جهاز",
        "طلب {product} رقم {order} متأخر عن ميعاد التوصيل إلى {city}",
        "العميل عايز ميعاد توصيل أو يلغي.",
        ("تم التأكد إن الطلب عدى أقصى مدة توصيل بيومين عمل.", "فريق الشحن حدد ميعاد جديد خلال 1 يوم عمل."),
        "الطلب اتسلم في الميعاد الجديد.",
        device_families=ALL_DEVICES,
    ),
    Scenario(
        "device_not_received",
        "delivery",
        "logistics",
        ("POL-DLV-004",),
        "جهاز مكتوب إنه اتسلم وما وصلش",
        "{product} من الطلب {order} مكتوب إنه اتسلم والعميل ما استلمش",
        "العميل عايز يتلاقى الطرد أو يسترد فلوسه.",
        (
            "البلاغ اتعمل خلال 48 ساعة؛ تم فتح تحقيق مع شركة الشحن.",
            "التحقيق خلص خلال 5 أيام عمل والطرد ما اتلقاش؛ العميل اختار بديل.",
        ),
        "تم شحن جهاز بديل وتسليمه.",
        priority="high",
        device_families=ALL_DEVICES,
    ),
    Scenario(
        "device_order_cancellation",
        "cancellation",
        "billing",
        ("POL-CAN-004", "POL-REF-001"),
        "إلغاء طلب جهاز",
        "إلغاء طلب {product} رقم {order} بعد ما اتأكد",
        "العميل عايز يلغي الطلب قبل الشحن.",
        ("الطلب كان في حالة Confirmed؛ تم الإلغاء من غير رسوم.",),
        "تم استرداد المبلغ كامل شامل التوصيل.",
        device_families=("phone", "laptop", "tablet", "accessory"),
    ),
    Scenario(
        "escalation_request",
        "other",
        "complaints",
        ("POL-ESC-001",),
        "العميل طلب مشرف",
        "العميل طلب يكلم مشرف بخصوص عطل النت المتكرر على باقة {package}",
        "العميل عايز يكلم مشرف.",
        ("العميل طلب موظف مرتين؛ تم طلب التحويل.", "المشرف كلم العميل."),
        "تمت مكالمة المشرف مع العميل.",
        escalated=True,
    ),
    Scenario(
        "coverage_inquiry",
        "other",
        "accounts",
        ("POL-PKG-004",),
        "سؤال عن تغطية النت",
        "العميل سأل عن توافر النت المنزلي في عنوانه في {city}",
        "العميل عايز يشترك في النت المنزلي.",
        ("العنوان مش متغطي حاليًا؛ تم تسجيل اهتمام العميل وهيوصله SMS لو الخدمة اتوفرت.",),
        "تم تسجيل الاهتمام.",
    ),
    Scenario(
        "complaint_service",
        "complaint",
        "complaints",
        ("POL-CMP-001",),
        "شكوى من المتابعة",
        "شكوى إن مكالمات سابقة عن عطل النت ما حدش تابعها",
        "العميل عايز حد يتابع حالته.",
        ("تم تسجيل الشكوى.", "متخصص الشكاوى كلم العميل خلال 2 يوم عمل."),
        "تم حل الشكوى خلال 7 أيام عمل.",
    ),
]


# Relative frequency of each scenario (telecom contact mix: outages, speed and billing dominate).
WEIGHTS = {
    "internet_outage": 5,
    "slow_speed": 4,
    "router_faulty": 3,
    "quota_exhausted": 3,
    "late_payment_suspension": 3,
    "invoice_dispute": 3,
    "payment_failed": 2,
    "duplicate_charge": 2,
    "cancellation_etf": 2,
    "plan_upgrade": 2,
}


@dataclass
class _Counters:
    call: int = 100000
    ticket: int = 100000
    calls: list[dict[str, Any]] = field(default_factory=list)


def _ts(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def generate() -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(SEED)  # noqa: S311 - deterministic synthetic data, not cryptography
    customers: list[dict[str, Any]] = []
    tickets: list[dict[str, Any]] = []
    c = _Counters()

    # Ticket-count profile: 8 customers with none, 14 with one, the rest 2-6 tickets.
    counts = [0] * 8 + [1] * 14 + [rng.choice([2, 3, 3, 3, 4, 4, 4, 5, 5, 6]) for _ in range(38)]
    rng.shuffle(counts)
    unused = list(SCENARIOS)
    rng.shuffle(unused)

    def new_call(customer: dict[str, Any], at: datetime) -> str:
        c.call += 1
        cid = f"SYN-CALL-{c.call}"
        duration = rng.randint(140, 720)
        c.calls.append(
            {
                "synthetic": True,
                "id": cid,
                "customer_id": customer["id"],
                "caller_phone_masked": customer["phone_masked"],
                "status": "ended",
                "language": customer["preferred_language"],
                "started_at": _ts(at),
                "ended_at": _ts(at + timedelta(seconds=duration)),
                "duration_s": float(duration),
                "end_reason": "synthetic_seed",
            }
        )
        return cid

    def age() -> int:  # ~35 % last 45 days, ~25 % 46-180 days, ~40 % older
        r = rng.random()
        return rng.randint(1, 45) if r < 0.35 else rng.randint(46, 180) if r < 0.6 else rng.randint(181, 600)

    for n, count in enumerate(counts, 1):
        name = FIRST_NAMES[(n - 1) % len(FIRST_NAMES)]
        lang = "en-US" if n % 5 == 0 else "ar-EG"
        phone = f"+999000{n:06d}"
        package = rng.choice(PACKAGES)
        customer = {
            "synthetic": True,
            "id": f"SYN-CUST-{n:04d}",
            "display_name": f"Synthetic Customer {n:04d} ({name})",
            "preferred_language": lang,
            "synthetic_test_phone": phone,
            "phone_masked": mask_phone(phone),
            "account_number": f"OC-ACC-{9000000 + n}",  # file only (no column); format of POL-GEN-002
            "home_package": package[0],
            "created_at": _ts(ANCHOR - timedelta(days=rng.randint(400, 900))),
            "ticket_profile": "",
        }
        customers.append(customer)
        chosen: list[Scenario] = []
        for days_ago in sorted((age() for _ in range(count)), reverse=True):
            # Similar-but-distinct issues: some customers get the same scenario twice.
            if unused:  # every scenario appears at least once
                scenario = unused.pop()
            elif chosen and rng.random() < 0.18:  # similar-but-distinct: same scenario again
                scenario = chosen[-1]
            else:
                scenario = rng.choices(SCENARIOS, weights=[WEIGHTS.get(x.key, 1) for x in SCENARIOS])[0]
            chosen.append(scenario)
            created = ANCHOR - timedelta(days=days_ago, hours=rng.randint(0, 10), minutes=rng.randint(0, 59))
            slots: dict[str, Any] = {
                "package": package[0],
                "quota": package[1],
                "speed": package[2],
                "price": package[3],
                "city": rng.choice(CITIES),
                "month": MONTHS_AR[(created.month - 2) % 12],
            }
            if scenario.device_families:
                product = rng.choice([d for d in DEVICES if d[1] in scenario.device_families])
                slots.update(
                    product=product[0],
                    family=product[1],
                    order=f"OC-ORD-{rng.randint(100000, 999999)}",
                    amount=rng.choice([450, 899, 1299, 3499, 7999, 12999, 18999]),
                )
            if scenario.derive is not None:
                scenario.derive(rng, slots)
            summary = scenario.summary.format(**slots)

            if days_ago <= 10:
                status = rng.choice(["open", "open", "open", "in_progress", "resolved"])
            elif days_ago <= 45:
                status = rng.choice(["open", "open", "in_progress", "in_progress", "resolved", "resolved", "closed"])
            else:
                status = rng.choice(["resolved", "resolved", "resolved", "closed", "in_progress"])
            reopened = status in ("open", "in_progress") and days_ago > 20 and rng.random() < 0.35
            n_actions = len(scenario.actions)
            progress = n_actions if status in ("resolved", "closed") else rng.randint(1, max(1, n_actions - 1))
            call_id = new_call(customer, created - timedelta(minutes=rng.randint(3, 15)))
            last_call_id = call_id
            t = created
            notes: list[dict[str, str]] = []
            for action in scenario.actions[:progress]:
                t += timedelta(hours=rng.randint(4, 72))
                notes.append({"at": _ts(min(t, ANCHOR)), "by": "موظف", "action": action.format(**slots)})
            resolved_at = None
            if status in ("resolved", "closed"):
                t += timedelta(hours=rng.randint(2, 48))
                resolved_at = min(t, ANCHOR)
            if reopened:
                t += timedelta(hours=rng.randint(2, 48))
                notes.append(
                    {
                        "at": _ts(min(t, ANCHOR)),
                        "by": "موظف",
                        "action": "تم إغلاق التذكرة كمحلولة: " + scenario.resolution.format(**slots),
                    }
                )
                t += timedelta(days=rng.randint(2, 15))
                notes.append(
                    {
                        "at": _ts(min(t, ANCHOR)),
                        "by": "موظف",
                        "action": "العميل اتصل تاني: المشكلة ما اتحلتش؛ تم إعادة فتح التذكرة.",
                    }
                )
                last_call_id = new_call(customer, min(t, ANCHOR) - timedelta(minutes=10))
            follow_up = status in ("open", "in_progress") and (reopened or rng.random() < 0.4)
            if follow_up:
                notes.append(
                    {
                        "at": _ts(min(t + timedelta(hours=1), ANCHOR)),
                        "by": "موظف",
                        "action": "مطلوب متابعة: الاتصال بالعميل وإبلاغه بالجديد.",
                    }
                )
            note_times = [datetime.fromisoformat(x["at"].replace("Z", "+00:00")) for x in notes]
            updated = min(max([created, *note_times]), ANCHOR)
            if resolved_at is not None:
                updated = max(updated, resolved_at)
            escalation = "escalated" if scenario.escalated or (reopened and rng.random() < 0.5) else "none"
            priority = "high" if scenario.priority == "high" or reopened or escalation == "escalated" else "normal"
            c.ticket += 1
            resolution = scenario.resolution.format(**slots) if resolved_at else None
            note_lines = [f"[SYNTHETIC] {x['at'][:10]} {x['by']}: {x['action']}" for x in notes]
            if resolution:
                note_lines.append(f"[SYNTHETIC] {resolved_at.date().isoformat()} الحل: {resolution}")
            family = slots.get("family", "home_internet" if "{package}" in scenario.summary else "service")
            tags = [scenario.key, family]
            if reopened:
                tags.append("reopened")
            if follow_up:
                tags.append("follow_up_required")
            if resolved_at and (ANCHOR - resolved_at).days <= 14:
                tags.append("recently_resolved")
            if resolved_at and (ANCHOR - resolved_at).days > 180:
                tags.append("old_resolved")
            facts = {k: v for k, v in slots.items() if not k.endswith(("_text", "_result"))}
            tickets.append(
                {
                    "synthetic": True,
                    "ticket_ref": f"SYN-TCK-{c.ticket}",
                    "customer_id": customer["id"],
                    "call_id": call_id,
                    "last_call_id": last_call_id,
                    "issue_fingerprint": issue_fingerprint(scenario.category, summary),
                    "category": scenario.category,
                    "subcategory": scenario.key,
                    "subject": scenario.subject.format(**slots),
                    "summary": summary,
                    "customer_request": scenario.request.format(**slots),
                    "status": status,
                    "priority": priority,
                    "created_at": _ts(created),
                    "updated_at": _ts(updated),
                    "last_activity_at": _ts(updated),
                    "resolved_at": _ts(resolved_at) if resolved_at else None,
                    "resolution_summary": resolution,
                    "previous_agent_notes": notes,
                    "notes": "\n".join(note_lines) or None,
                    "related_order_id": slots.get("order"),
                    "related_policy_ids": list(scenario.policies),
                    "facts": facts,
                    "channel": rng.choice(CHANNELS),
                    "language": customer["preferred_language"],
                    "assigned_team": scenario.team,
                    "escalation_status": escalation,
                    "reopened_count": 1 if reopened else 0,
                    "tags": tags,
                }
            )
        mine = [tk for tk in tickets if tk["customer_id"] == customer["id"]]
        open_count = sum(tk["status"] in ("open", "in_progress") for tk in mine)
        customer["ticket_profile"] = (
            "no_tickets" if not mine else "one_ticket" if len(mine) == 1 else "multiple_tickets"
        ) + (f"; open={open_count}" if mine else "")
    return {"customers": customers, "calls": c.calls, "tickets": tickets}


def write(data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []

    def jsonl(name: str, rows: list[dict[str, Any]], description: str) -> None:
        path = OUT / name
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        files.append(_file_entry(path, "application/x-ndjson", len(rows), description))

    jsonl(
        "customers.jsonl", data["customers"], "Synthetic customers -> table customers (phone_hash computed at import)."
    )
    jsonl("calls.jsonl", data["calls"], "Historical calls referenced by tickets.call_id / last_call_id -> table calls.")
    jsonl("tickets.jsonl", data["tickets"], "Historical tickets (Arabic text) with full metadata -> table tickets.")

    cols = [
        "ticket_ref",
        "customer_id",
        "call_id",
        "category",
        "subcategory",
        "status",
        "priority",
        "subject",
        "summary",
        "created_at",
        "updated_at",
        "resolved_at",
        "related_order_id",
        "assigned_team",
        "escalation_status",
        "reopened_count",
        "channel",
        "language",
        "tags",
        "related_policy_ids",
    ]
    path = OUT / "tickets.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # BOM: Excel shows Arabic correctly
        w = csv.writer(f)
        w.writerow(cols)
        for t in data["tickets"]:
            w.writerow([";".join(t[k]) if isinstance(t[k], list) else ("" if t[k] is None else t[k]) for k in cols])
    files.append(_file_entry(path, "text/csv", len(data["tickets"]), "Flat view of tickets for inspection."))

    path = OUT / "customer_ticket_map.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "customer_id",
                "account_number",
                "synthetic_test_phone",
                "phone_masked",
                "preferred_language",
                "home_package",
                "ticket_count",
                "open_tickets",
                "resolved_tickets",
                "ticket_refs",
                "profile",
            ]
        )
        for cu in data["customers"]:
            mine = [t for t in data["tickets"] if t["customer_id"] == cu["id"]]
            w.writerow(
                [
                    cu["id"],
                    cu["account_number"],
                    cu["synthetic_test_phone"],
                    cu["phone_masked"],
                    cu["preferred_language"],
                    cu["home_package"],
                    len(mine),
                    sum(t["status"] in ("open", "in_progress") for t in mine),
                    sum(t["status"] in ("resolved", "closed") for t in mine),
                    ";".join(t["ticket_ref"] for t in mine),
                    cu["ticket_profile"],
                ]
            )
    files.append(_file_entry(path, "text/csv", len(data["customers"]), "Customer -> ticket mapping for test calls."))
    return {"files": files}


def _file_entry(path: Path, fmt: str, records: int, description: str) -> dict[str, Any]:
    return {
        "file": path.name,
        "format": fmt,
        "records": records,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "description": description,
        "blob_archive_path": f"seed-data/historical-tickets/{DATASET_VERSION}/{path.name}",
    }


def main() -> int:
    data = generate()
    written = write(data)
    tickets = data["tickets"]
    stats = {
        "customers": len(data["customers"]),
        "calls": len(data["calls"]),
        "tickets": len(tickets),
        "by_status": {s: sum(t["status"] == s for t in tickets) for s in TICKET_STATUSES},
        "by_priority": {p: sum(t["priority"] == p for t in tickets) for p in TICKET_PRIORITIES},
        "by_category": {cat: sum(t["category"] == cat for t in tickets) for cat in TICKET_CATEGORIES},
        "by_subcategory": {s.key: sum(t["subcategory"] == s.key for t in tickets) for s in SCENARIOS},
        "reopened": sum(t["reopened_count"] > 0 for t in tickets),
        "follow_up_required": sum("follow_up_required" in t["tags"] for t in tickets),
        "recently_resolved": sum("recently_resolved" in t["tags"] for t in tickets),
        "old_resolved": sum("old_resolved" in t["tags"] for t in tickets),
        "customer_profiles": {
            p: sum(cu["ticket_profile"].startswith(p) for cu in data["customers"])
            for p in ("no_tickets", "one_ticket", "multiple_tickets")
        },
    }
    manifest = {
        "synthetic": True,
        "notice": NOTICE,
        "dataset": "historical-tickets",
        "version": DATASET_VERSION,
        "business": "fictional telecom operator 'Orbita Connect': home internet, postpaid lines, devices",
        "ticket_text_language": "ar",
        "generator": "python -m scripts.generate_ticket_dataset",
        "random_seed": SEED,
        "anchor_date": _ts(ANCHOR),
        "identifier_prefixes": {"customer": "SYN-CUST-", "call": "SYN-CALL-", "ticket": "SYN-TCK-"},
        "test_phone_numbers": "+999000NNNNNN (country code 999 is unassigned; never a real subscriber)",
        "phone_hash": "not stored; computed at import as HMAC-SHA256(SECURITY_PHONE_HASH_PEPPER, digits of the "
        "test phone) by app.database.repositories.calls.hash_phone - the same function used for live callers",
        "schema_mapping": {
            "customers": {
                "id": "customers.id",
                "display_name": "customers.display_name",
                "preferred_language": "customers.preferred_language",
                "phone_masked": "customers.phone_masked",
                "synthetic_test_phone": "-> customers.phone_hash",
                "account_number, home_package": "file only",
            },
            "calls": {
                k: f"calls.{k}"
                for k in (
                    "id",
                    "customer_id",
                    "caller_phone_masked",
                    "status",
                    "language",
                    "started_at",
                    "ended_at",
                    "duration_s",
                    "end_reason",
                )
            },
            "tickets": {
                "ticket_ref": "tickets.ticket_ref",
                "customer_id": "tickets.customer_id",
                "call_id": "tickets.call_id",
                "last_call_id": "tickets.last_call_id",
                "issue_fingerprint": "tickets.issue_fingerprint",
                "category": "tickets.category",
                "summary": "tickets.summary",
                "status": "tickets.status",
                "priority": "tickets.priority",
                "created_at": "tickets.created_at",
                "updated_at": "tickets.updated_at",
                "resolved_at": "tickets.resolved_at",
                "notes": "tickets.notes (previous_agent_notes + resolution_summary, one line each, newest last)",
                "subject, subcategory, customer_request, related_order_id, related_policy_ids, facts, channel, "
                "language, assigned_team, escalation_status, reopened_count, tags, last_activity_at": "file only",
            },
        },
        "allowed_values": {
            "category": list(TICKET_CATEGORIES),
            "status": list(TICKET_STATUSES),
            "priority": list(TICKET_PRIORITIES),
        },
        "statistics": stats,
        **written,
        "import": "python -m scripts.seed_historical_tickets --data-dir data/seed/historical_tickets",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
