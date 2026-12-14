"""Build the general capability control eval pack and CLEAN non-overfitted preservation SFT rows (V3).

V3 fixes over V1/V2:
1. ZERO verbatim system-prompt reuse from eval general controls (removed the
   exact 'Follow the request exactly. Output only the requested result.' prompt!).
2. ZERO bare-integer math suppression — all math preservation rows use concise
   step-by-step Chain-of-Thought reasoning ending with 'Answer: <value>' so Qwen3-4B
   retains its ~95% reasoning math accuracy instead of regressing to 73%.
3. Diverse general-assistant preservation: bilingual ID/EN QA, CoT math, multi-arg
   varied tool schemas, and structured writing — completely disjoint in vocabulary,
   system prompts, and schemas from the 100 fixed eval controls.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
FINAL_BENCH = REPO_ROOT / "final-entry" / "benchmark"


# Diverse multi-argument tool schemas completely disjoint from eval controls
_MULTI_TOOLS = [
    ("schedule_backup", {"cluster": "string", "retention_days": "integer"}, "Schedule a backup for cluster {cluster} keeping snapshots for {retention_days} days.", {"cluster": "prod-jkt-01", "retention_days": 14}),
    ("query_weather", {"city": "string", "unit": "string"}, "Check the current forecast for {city} in {unit}.", {"city": "Bandung", "unit": "celsius"}),
    ("create_invoice", {"client": "string", "amount_idr": "integer"}, "Create an invoice for {client} totaling {amount_idr} IDR.", {"client": "PT Nusantara", "amount_idr": 4500000}),
    ("assign_reviewer", {"pr_number": "integer", "reviewer": "string"}, "Assign pull request #{pr_number} to {reviewer}.", {"pr_number": 318, "reviewer": "dian"}),
    ("set_alert_threshold", {"metric": "string", "limit": "integer"}, "Set an alert on {metric} when it exceeds {limit}.", {"metric": "p95_latency_ms", "limit": 850}),
    ("book_meeting_room", {"room": "string", "minutes": "integer"}, "Book room {room} for {minutes} minutes.", {"room": "Merapi-3F", "minutes": 45}),
    ("export_table", {"table_name": "string", "format": "string"}, "Export table {table_name} as {format}.", {"table_name": "shipments_2025", "format": "parquet"}),
    ("rotate_certificate", {"domain": "string", "days_valid": "integer"}, "Rotate TLS certificate for {domain} valid for {days_valid} days.", {"domain": "api.example.id", "days_valid": 90}),
    ("resize_worker_pool", {"queue": "string", "replicas": "integer"}, "Scale the {queue} worker pool to {replicas} replicas.", {"queue": "pdf-ocr", "replicas": 6}),
    ("archive_ticket", {"ticket_id": "string", "reason": "string"}, "Archive support ticket {ticket_id} with reason {reason}.", {"ticket_id": "SUP-8841", "reason": "resolved"}),
    ("log_shipment", {"origin": "string", "weight_kg": "integer"}, "Log a freight shipment from {origin} weighing {weight_kg} kg.", {"origin": "Surabaya", "weight_kg": 125}),
    ("update_dns_ttl", {"record": "string", "ttl_seconds": "integer"}, "Update DNS TTL for {record} to {ttl_seconds} seconds.", {"record": "cdn.example.id", "ttl_seconds": 300}),
]

_TOOL_SYS_VARIANTS = [
    "You are an assistant with access to functions. Pick the best matching function and reply with JSON {\"name\": ..., \"arguments\": {...}}.\nFunctions:\n",
    "Select the appropriate function call and return only valid JSON with keys name and arguments.\nAvailable functions:\n",
    "Anda adalah asisten pemanggil fungsi. Kembalikan satu objek JSON valid dengan kunci name dan arguments.\nDaftar fungsi:\n",
]

_GENERAL_QA = [
    ("Explain in two sentences why unit tests should be deterministic.",
     "Deterministic unit tests produce the same pass or fail outcome on every run given identical code, making regressions immediately identifiable. Flaky tests erode developer trust and waste engineering time chasing non-existent bugs."),
    ("Apa perbedaan utama antara Undang-Undang dan Peraturan Pemerintah di Indonesia?",
     "Undang-Undang dibentuk bersama oleh DPR dan Presiden untuk mengatur materi muatan pokok secara nasional, sedangkan Peraturan Pemerintah ditetapkan oleh Presiden untuk menjalankan Undang-Undang sebagaimana mestinya."),
    ("What is the time complexity of binary search on a sorted array of length n, and why?",
     "Binary search runs in O(log n) time because each comparison compares the target with the middle element and discards half of the remaining search interval."),
    ("Jelaskan singkat perbedaan antara precision dan recall dalam klasifikasi biner.",
     "Precision mengukur proporsi prediksi positif yang benar-benar positif (TP / (TP + FP)), sedangkan recall mengukur proporsi kasus positif aktual yang berhasil ditemukan model (TP / (TP + FN))."),
    ("Why does HTTP 429 occur when calling an API, and how should a client handle it?",
     "HTTP 429 (Too Many Requests) indicates that the client has exceeded the server's rate limit. Clients should respect the Retry-After header and back off exponentially with jitter before retrying."),
    ("What is the difference between a left join and an inner join in SQL?",
     "An inner join returns only rows with matching keys in both tables, whereas a left join preserves all rows from the left table and fills unmatched right-table columns with NULL."),
    ("Sebutkan tiga contoh sumber energi terbarukan.",
     "Tiga contoh sumber energi terbarukan adalah energi surya (matahari), energi angin, dan energi panas bumi (geotermal)."),
    ("Why is cross-validation useful when tuning hyperparameters on a small dataset?",
     "Cross-validation evaluates each hyperparameter setting across multiple train/validation splits, reducing variance from any single lucky split and helping prevent overfitting to a small validation set."),
    ("What does idempotency mean for a REST API endpoint?",
     "An endpoint is idempotent if making the same request multiple times produces the same server state as making it once, such as PUT or DELETE requests."),
    ("Apa fungsi indeks (index) pada basis data relasional seperti PostgreSQL?",
     "Indeks mempercepat pencarian dan pengurutan baris berdasarkan kolom tertentu tanpa memindai seluruh tabel, dengan kompromi tambahan ruang penyimpanan dan sedikit biaya saat penulisan data."),
    ("Summarize the purpose of a SHA-256 checksum in software releases.",
     "A SHA-256 checksum is a fixed-length cryptographic digest of a file that lets recipients verify the file was not corrupted in transit or tampered with after release."),
    ("Mengapa pemisahan data train dan test secara temporal penting untuk dokumen berita atau hukum?",
     "Pemisahan temporal mencegah kebocoran informasi masa depan dan mengukur kemampuan model menggeneralisasi pada dokumen baru yang terbit setelah tanggal pelatihan."),
]


def make_clean_preservation_rows(
    eval_system_texts: set[str],
    eval_user_texts: set[str],
    seed: int = 20261213,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    # 1. 180 diverse multi-argument tool-calling rows (completely disjoint schemas & prompts)
    cities = ["Semarang", "Makassar", "Medan", "Denpasar", "Yogyakarta", "Balikpapan", "Palembang", "Manado"]
    clients = ["CV Maju", "PT Karya", "PT Sinar", "Yayasan Cendekia", "Koperasi Sejahtera"]
    reviewers = ["budi", "siti", "raka", "nadia", "fajar", "putri"]
    for r_idx in range(15):
        for t_idx, (fn, schema, tmpl, base_args) in enumerate(_MULTI_TOOLS):
            others = rng.sample([t for t in _MULTI_TOOLS if t[0] != fn], rng.choice([2, 3]))
            pool = [(fn, schema, tmpl, base_args), *others]
            rng.shuffle(pool)
            desc = "\n".join(
                f"- {name}(" + ", ".join(f"{k}: {v}" for k, v in sc.items()) + ")"
                for name, sc, _, _ in pool
            )
            args = dict(base_args)
            for k, v in list(args.items()):
                if isinstance(v, int):
                    args[k] = v + (r_idx + 1) * 7
                elif k == "city":
                    args[k] = cities[(r_idx + t_idx) % len(cities)]
                elif k == "client":
                    args[k] = clients[(r_idx + t_idx) % len(clients)]
                elif k == "reviewer":
                    args[k] = reviewers[(r_idx + t_idx) % len(reviewers)]
                elif k == "cluster":
                    args[k] = f"prod-region-{(r_idx % 9) + 1}"
                elif k == "ticket_id":
                    args[k] = f"SUP-{7100 + r_idx * 13}"
            sys_msg = _TOOL_SYS_VARIANTS[(r_idx + t_idx) % len(_TOOL_SYS_VARIANTS)] + desc
            user_msg = tmpl.format(**args)
            ans = json.dumps({"name": fn, "arguments": args}, ensure_ascii=False, separators=(",", ":"))
            assert sys_msg not in eval_system_texts
            assert user_msg not in eval_user_texts
            rows.append({
                "kind": "preserve_tool_multi",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": ans},
                ],
            })

    # 2. 120 Step-by-step Chain-of-Thought math rows (preserves Qwen3 reasoning!)
    math_sys = "You are a helpful math assistant. Show concise step-by-step working, then conclude with the final result."
    assert math_sys not in eval_system_texts
    for i in range(120):
        kind = i % 5
        if kind == 0:
            a, b, c = rng.randint(12, 48), rng.randint(4, 15), rng.randint(10, 60)
            res = a * b - c
            q = f"Compute {a} * {b} - {c}."
            ans = f"First multiply {a} * {b} = {a * b}.\nThen subtract {c}: {a * b} - {c} = {res}.\n\nAnswer: {res}"
        elif kind == 1:
            x = rng.randint(3, 19)
            coef = rng.randint(3, 9)
            sub = rng.randint(5, 29)
            rhs = coef * x - sub
            q = f"Solve for x: {coef}x - {sub} = {rhs}."
            ans = f"Add {sub} to both sides: {coef}x = {rhs + sub}.\nDivide by {coef}: x = {x}.\n\nAnswer: {x}"
        elif kind == 2:
            w = rng.randint(5, 18)
            h = rng.randint(6, 22)
            area = w * h
            perim = 2 * (w + h)
            q = f"A rectangle has area {area} and width {w}. What is its perimeter?"
            ans = f"Length = area / width = {area} / {w} = {h}.\nPerimeter = 2 * ({w} + {h}) = 2 * {w + h} = {perim}.\n\nAnswer: {perim}"
        elif kind == 3:
            nums = rng.sample(range(5, 65), 5)
            s_nums = sorted(nums)
            med = s_nums[2]
            q = f"Find the median of {', '.join(map(str, nums))}."
            ans = f"Sort the five numbers in ascending order: {', '.join(map(str, s_nums))}.\nThe middle (3rd) value is {med}.\n\nAnswer: {med}"
        else:
            p = rng.choice([10, 15, 20, 25, 30])
            base = rng.randint(4, 25) * 20
            val = (p * base) // 100
            q = f"What is {p}% of {base}?"
            ans = f"{p}% of {base} = ({p} / 100) * {base} = {val}.\n\nAnswer: {val}"
        if q in eval_user_texts:
            continue
        rows.append({
            "kind": "preserve_math_cot",
            "messages": [
                {"role": "system", "content": math_sys},
                {"role": "user", "content": q},
                {"role": "assistant", "content": ans},
            ],
        })

    # 3. 120 Bilingual general QA & instruction-following rows (varied natural prompts, ZERO control prompt reuse)
    qa_sys = "You are a clear, accurate bilingual assistant."
    assert qa_sys not in eval_system_texts
    for q, a in _GENERAL_QA:
        assert q not in eval_user_texts
        rows.append({
            "kind": "preserve_general_qa",
            "messages": [
                {"role": "system", "content": qa_sys},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        })

    # Natural formatting & text-processing tasks with distinct wording and system prompts
    topics = [
        ("Jakarta", "Indonesia", "Java"), ("Tokyo", "Japan", "Honshu"), ("Nairobi", "Kenya", "East Africa"),
        ("Lisbon", "Portugal", "Iberia"), ("Ottawa", "Canada", "North America"), ("Lima", "Peru", "South America"),
        ("Seoul", "South Korea", "East Asia"), ("Accra", "Ghana", "West Africa"), ("Oslo", "Norway", "Scandinavia"),
        ("Suva", "Fiji", "Oceania"), ("Hanoi", "Vietnam", "Southeast Asia"), ("Bogota", "Colombia", "Andes"),
        ("Manila", "Philippines", "Luzon"), ("Rabat", "Morocco", "North Africa"), ("Prague", "Czechia", "Central Europe"),
        ("Amman", "Jordan", "Levant"), ("Bern", "Switzerland", "Alps"), ("Doha", "Qatar", "Arabian Peninsula"),
    ]
    fmt_sys_list = [
        "Respond concisely according to the user's formatting preference.",
        "You are a helpful text-formatting assistant.",
        "Jawab singkat sesuai format yang diminta pengguna.",
    ]
    for i, (city, country, region) in enumerate(topics):
        s_msg = fmt_sys_list[i % len(fmt_sys_list)]
        assert s_msg not in eval_system_texts
        cases = [
            (f"Write '{city}' and '{country}' separated by a colon with no extra text.", f"{city}: {country}"),
            (f"List {city}, {country}, and {region} as a comma-separated line in lowercase.", f"{city.lower()}, {country.lower()}, {region.lower()}"),
            (f"Return a JSON object with keys city and country for {city} in {country}.", json.dumps({"city": city, "country": country})),
            (f"Give the acronym formed by the first letters of {city}, {country}, and {region} in uppercase.", f"{city[0]}{country[0]}{region[0]}".upper()),
            (f"How many words are in the phrase '{city} is the capital of {country}'? Reply with a short sentence.", f"There are {len((city + ' is the capital of ' + country).split())} words in that phrase."),
            (f"Tuliskan nama kota {city} dalam huruf kapital diikuti tanda seru.", f"{city.upper()}!"),
        ]
        for u, a in cases:
            assert u not in eval_user_texts
            rows.append({
                "kind": "preserve_natural_format",
                "messages": [
                    {"role": "system", "content": s_msg},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a},
                ],
            })

    rng.shuffle(rows)
    return rows


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "controls"
    out_dir.mkdir(exist_ok=True)

    answers = [json.loads(l) for l in (FINAL_BENCH / "control-answers.jsonl").read_text().splitlines() if l.strip()]
    ans_ids = {r["id"] for r in answers}
    all_prompts = [json.loads(l) for l in (FINAL_BENCH / "prompts.jsonl").read_text().splitlines() if l.strip()]
    ctrl_prompts = [r for r in all_prompts if r["id"] in ans_ids]
    assert len(ctrl_prompts) == len(answers) == 100

    eval_systems = {m["content"] for r in ctrl_prompts for m in r["messages"] if m["role"] == "system"}
    eval_users = {r["messages"][-1]["content"] for r in ctrl_prompts}
    preserve = make_clean_preservation_rows(eval_systems, eval_users)

    with (out_dir / "control_prompts.jsonl").open("w", encoding="utf-8") as f:
        for r in ctrl_prompts:
            f.write(json.dumps({
                "id": r["id"],
                "kind": "general_control",
                "max_new_tokens": 256,
                "messages": r["messages"],
            }, ensure_ascii=False) + "\n")

    with (out_dir / "control_answers.jsonl").open("w", encoding="utf-8") as f:
        for r in answers:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with (out_dir / "preserve_train_v3.jsonl").open("w", encoding="utf-8") as f:
        for r in preserve:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for fn in ("control_prompts.jsonl", "control_answers.jsonl", "preserve_train_v3.jsonl"):
        p = out_dir / fn
        n = len(p.read_text().splitlines())
        print(fn, n, hashlib.sha256(p.read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    main()
