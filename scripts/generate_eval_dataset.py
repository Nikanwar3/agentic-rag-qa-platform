"""
Generates data/eval_qa.json: a 100+ question benchmark over
data/sample_document.txt, synthesized from a hand-verified fact table so
every (question, expected_answer, expected_keywords) triple is checked
against the source document rather than hallucinated.

Three question types:
  - factual:     one fact from the document, three phrasings each.
  - multi_hop:   two facts combined into a single question, requiring the
                 retriever to surface (and the generator to use) both.
  - out_of_scope: a plausible HR question the document never addresses --
                 expected_answer is the refusal string, expected_keywords is
                 empty (so retrieval metrics correctly skip it; see
                 app/evaluation/metrics.py:evaluate_retrieval).

Run with:
    python scripts/generate_eval_dataset.py
"""

import json
import os

OUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "eval_qa.json")

REFUSAL = "Not mentioned in the document."

# Each fact: (key, expected_keywords, expected_answer, [question phrasings])
FACTS = {
    "remote_days": (
        ["five"],
        "Employees may work remotely up to five days a week, subject to manager approval.",
        [
            "How many days a week can employees work remotely?",
            "Up to how many days per week are full-time employees eligible to work remotely?",
            "What is the maximum number of remote work days allowed per week?",
        ],
    ),
    "core_hours": (
        ["10:00 am", "4:00 pm"],
        "Employees must be reachable during core hours, from 10:00 AM to 4:00 PM in their local time zone.",
        [
            "During what hours must remote employees be reachable?",
            "What are the core working hours employees must be available during?",
            "Between what times must employees be reachable in their local time zone?",
        ],
    ),
    "onboarding_period": (
        ["30-day"],
        "New hires must complete a 30-day in-office onboarding period before switching to a remote schedule.",
        [
            "How long is the in-office onboarding period for new hires before they can go remote?",
            "How many days must a new hire work in-office before switching to a remote schedule?",
            "What is the onboarding period new hires must complete before remote eligibility?",
        ],
    ),
    "insurance_eligibility": (
        ["90"],
        "Employees become eligible for health insurance coverage after 90 days of continuous employment.",
        [
            "After how many days of employment are employees eligible for health insurance?",
            "How many days of continuous employment are required before health insurance eligibility begins?",
            "When do employees become eligible for health insurance coverage?",
        ],
    ),
    "insurance_premium_split": (
        ["100%", "50%"],
        "The company covers 100% of the employee's premium and 50% of dependents' premiums.",
        [
            "What percentage of the employee's health insurance premium does the company cover?",
            "How much of an employee's own premium versus their dependents' premiums does the company pay?",
            "What share of dependents' insurance premiums does the company cover?",
        ],
    ),
    "insurance_coverage_scope": (
        ["dental", "vision"],
        "Health insurance coverage includes dental and vision as standard, with no additional opt-in required.",
        [
            "Does health insurance coverage include dental and vision?",
            "Is dental and vision coverage included by default, or does it require opting in?",
            "What types of coverage are included standard with health insurance?",
        ],
    ),
    "stipend_amount": (
        ["15,000", "15000"],
        "Every employee receives an annual learning stipend of INR 15,000.",
        [
            "What is the annual learning stipend amount?",
            "How much is the yearly learning and development stipend per employee?",
            "What amount can employees spend annually on courses and certifications through the learning stipend?",
        ],
    ),
    "stipend_rollover": (
        ["does not roll over", "roll over"],
        "Unused learning stipend does not roll over to the following year.",
        [
            "Does unused learning stipend roll over to the next year?",
            "What happens to unused learning stipend at the end of the year?",
            "Can employees carry over unused learning stipend into the following year?",
        ],
    ),
    "stipend_reimbursement_window": (
        ["60 days"],
        "Reimbursement requests for the learning stipend must be submitted within 60 days of purchase.",
        [
            "Within how many days of purchase must learning stipend reimbursement requests be submitted?",
            "What is the deadline for submitting a learning stipend reimbursement request after a purchase?",
            "How long do employees have to file a reimbursement request after spending the learning stipend?",
        ],
    ),
    "pto_accrual": (
        ["1.5"],
        "Employees accrue 1.5 days of paid time off per month.",
        [
            "How much paid time off do employees accrue per month?",
            "What is the monthly PTO accrual rate for employees?",
            "How many PTO days does an employee earn each month?",
        ],
    ),
    "pto_cap": (
        ["18 days"],
        "Paid time off accrual is capped at 18 days per year.",
        [
            "What is the annual cap on accrued paid time off?",
            "How many PTO days can an employee accrue in a year at most?",
            "Is there a yearly limit on how much PTO employees can accrue?",
        ],
    ),
    "pto_carryover": (
        ["carried over"],
        "Unused PTO up to 5 days may be carried over into the next calendar year.",
        [
            "How many unused PTO days can be carried over into the next calendar year?",
            "What is the maximum number of PTO days employees can roll into the following year?",
            "Up to how many PTO days may be carried over year to year?",
        ],
    ),
    "sick_leave_cap": (
        ["no cap"],
        "There is no cap on sick leave.",
        [
            "Is there a cap on the number of sick leave days employees can take?",
            "Does the policy limit how much sick leave an employee can use?",
            "What is the maximum amount of sick leave allowed per year?",
        ],
    ),
    "sick_leave_signoff": (
        ["3 consecutive days", "three consecutive"],
        "Absences longer than 3 consecutive days require a manager's sign-off.",
        [
            "After how many consecutive sick days is a manager's sign-off required?",
            "How many consecutive days of sick leave trigger a requirement for manager approval?",
            "What sick-leave duration requires a manager's sign-off?",
        ],
    ),
    "equipment_allowance": (
        ["20,000", "20000"],
        "New employees receive a one-time home office allowance of INR 20,000.",
        [
            "What is the home office equipment allowance for new employees?",
            "How much is the one-time home office allowance given to new hires?",
            "What amount do new employees receive to set up their home office?",
        ],
    ),
    "equipment_ownership": (
        ["company property"],
        "Laptops are provided directly by the company and remain company property.",
        [
            "Who owns the laptops provided to employees?",
            "Do company-provided laptops remain company property?",
            "Are employee laptops owned by the employee or the company?",
        ],
    ),
    "review_frequency": (
        ["twice", "april", "october"],
        "Performance reviews are conducted twice a year, in April and October.",
        [
            "How often are performance reviews conducted?",
            "In which months are performance reviews held?",
            "How many times a year do performance reviews take place?",
        ],
    ),
    "review_rating_scale": (
        ["five-point", "five point"],
        "Performance ratings use a five-point scale.",
        [
            "What rating scale is used for performance reviews?",
            "How many points are on the performance rating scale?",
            "Is the performance review rating scale numeric, and if so, out of how many points?",
        ],
    ),
    "review_comp_timing": (
        ["month following"],
        "Compensation adjustments tied to performance reviews take effect the month following the review cycle.",
        [
            "When do compensation adjustments from performance reviews take effect?",
            "How soon after a review cycle do pay adjustments take effect?",
            "What is the timing for compensation changes resulting from a performance review?",
        ],
    ),
    "parental_leave_primary": (
        ["26 weeks"],
        "Primary caregivers are entitled to 26 weeks of paid parental leave.",
        [
            "How many weeks of paid parental leave do primary caregivers get?",
            "What is the paid parental leave entitlement for a primary caregiver?",
            "How long is paid parental leave for employees who are the primary caregiver?",
        ],
    ),
    "parental_leave_secondary": (
        ["4 weeks"],
        "Secondary caregivers are entitled to 4 weeks of paid parental leave.",
        [
            "How many weeks of paid parental leave do secondary caregivers get?",
            "What is the parental leave entitlement for a secondary caregiver?",
            "How long is paid parental leave for an employee who is a secondary caregiver?",
        ],
    ),
    "parental_leave_window": (
        ["12 months"],
        "Parental leave must be taken within 12 months of the child's birth or adoption.",
        [
            "Within how many months of a child's birth or adoption must parental leave be taken?",
            "What is the deadline for using parental leave after a child's birth or adoption?",
            "How long after a birth or adoption can an employee still take parental leave?",
        ],
    ),
    "remote_manager_approval": (
        ["manager approval"],
        "Remote work eligibility is subject to manager approval.",
        [
            "Is manager approval required for an employee to work remotely?",
            "Whose approval is required before an employee can work remotely?",
            "Does remote work eligibility depend on manager sign-off?",
        ],
    ),
}

MULTI_HOP = [
    (
        "How many days a week can employees work remotely, and during what hours must they be reachable?",
        ["five", "10:00 am", "4:00 pm"],
        ("Employees may work remotely up to five days a week and must be reachable during core hours, "
        "10:00 AM to 4:00 PM in their local time zone."),
    ),
    (
        ("After how many days are employees eligible for health insurance, and what percentage of the "
        "premium does the company cover for the employee?"),
        ["90", "100%"],
        ("Employees are eligible for health insurance after 90 days of continuous employment, and the "
        "company covers 100% of the employee's premium."),
    ),
    (
        ("What is the annual learning stipend amount, and within how many days must reimbursement "
        "requests be submitted?"),
        ["15,000", "60 days"],
        ("The annual learning stipend is INR 15,000, and reimbursement requests must be submitted within "
        "60 days of purchase."),
    ),
    (
        "How many days of PTO do employees accrue per month, and what is the annual cap?",
        ["1.5", "18 days"],
        "Employees accrue 1.5 days of PTO per month, capped at 18 days per year.",
    ),
    (
        ("How many PTO days can be carried over to the next year, and after how many consecutive sick "
        "days is manager sign-off required?"),
        ["carried over", "3 consecutive"],
        ("Up to 5 days of unused PTO may be carried over, and absences longer than 3 consecutive sick "
        "days require a manager's sign-off."),
    ),
    (
        "What is the home office allowance for new employees, and who owns the laptops provided?",
        ["20,000", "company property"],
        ("New employees get a one-time home office allowance of INR 20,000, and laptops are provided by "
        "the company and remain company property."),
    ),
    (
        "How often are performance reviews conducted, and what scale is used for ratings?",
        ["twice", "five-point"],
        "Performance reviews are conducted twice a year and ratings use a five-point scale.",
    ),
    (
        ("In which months are performance reviews conducted, and when do resulting compensation "
        "adjustments take effect?"),
        ["april", "october", "month following"],
        ("Performance reviews are conducted in April and October, and compensation adjustments take "
        "effect the month following the review cycle."),
    ),
    (
        "How many weeks of paid parental leave do primary caregivers get compared to secondary caregivers?",
        ["26 weeks", "4 weeks"],
        "Primary caregivers get 26 weeks of paid parental leave, while secondary caregivers get 4 weeks.",
    ),
    (
        ("How many weeks of paid parental leave do primary caregivers receive, and within how many "
        "months of the birth or adoption must it be used?"),
        ["26 weeks", "12 months"],
        ("Primary caregivers receive 26 weeks of paid parental leave, which must be taken within 12 "
        "months of the child's birth or adoption."),
    ),
    (
        ("Before switching to a remote schedule, how many days must new hires spend onboarding "
        "in-office, and how many days a week can they then work remotely?"),
        ["30-day", "five"],
        ("New hires must complete a 30-day in-office onboarding period, after which they may work "
        "remotely up to five days a week."),
    ),
    (
        ("Does health insurance coverage include dental and vision, and what percentage of dependents' "
        "premiums does the company cover?"),
        ["dental", "vision", "50%"],
        ("Health insurance includes dental and vision as standard, and the company covers 50% of "
        "dependents' premiums."),
    ),
    (
        "What is the annual learning stipend amount, and does unused stipend roll over to the next year?",
        ["15,000", "roll over"],
        ("The annual learning stipend is INR 15,000, and unused stipend does not roll over to the "
        "following year."),
    ),
    (
        "Is there a cap on sick leave days, and what is the annual cap on accrued PTO?",
        ["no cap", "18 days"],
        "There is no cap on sick leave, while accrued PTO is capped at 18 days per year.",
    ),
    (
        ("What is the home office equipment allowance amount, and what is the separate annual learning "
        "stipend amount?"),
        ["20,000", "15,000"],
        ("The home office equipment allowance is INR 20,000, separate from the annual learning stipend "
        "of INR 15,000."),
    ),
]

OUT_OF_SCOPE = [
    "Does the company provide a 401(k) or retirement savings match?",
    "Is there a dress code policy for the office?",
    "What is the referral bonus amount for employee referrals?",
    "Does the company offer stock options or equity grants?",
    "What is the policy on bereavement leave?",
    "How many paid company holidays are there per year?",
    "Is there a gym membership reimbursement benefit?",
    "What is the overtime pay policy for non-exempt employees?",
    "Does the company cover relocation expenses for new hires?",
    "What is the policy on jury duty leave?",
    "Is visa sponsorship available for international candidates?",
    "What is the employee discount program for company products?",
    "How much is the annual performance bonus, in dollar terms?",
    "Is there a pet-friendly office policy?",
    "What is the company's policy on volunteer time off?",
    "Does the company provide childcare subsidies?",
    "What is the dress code for client-facing roles?",
    "Is there a formal mentorship program for new employees?",
    "Does the company provide a remote work stipend for international contractors?",
    "Does the company offer tuition reimbursement for a full degree program?",
]


def build_dataset() -> list[dict]:
    items = []
    for key, (keywords, expected_answer, phrasings) in FACTS.items():
        for phrasing in phrasings:
            items.append({
                "question": phrasing,
                "expected_keywords": keywords,
                "expected_answer": expected_answer,
                "question_type": "factual",
                "is_answerable": True,
                "fact_key": key,
            })

    for question, keywords, expected_answer in MULTI_HOP:
        items.append({
            "question": question,
            "expected_keywords": keywords,
            "expected_answer": expected_answer,
            "question_type": "multi_hop",
            "is_answerable": True,
            "fact_key": None,
        })

    for question in OUT_OF_SCOPE:
        items.append({
            "question": question,
            "expected_keywords": [],
            "expected_answer": REFUSAL,
            "question_type": "out_of_scope",
            "is_answerable": False,
            "fact_key": None,
        })

    return items


def main() -> None:
    dataset = build_dataset()
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    by_type = {}
    for item in dataset:
        by_type[item["question_type"]] = by_type.get(item["question_type"], 0) + 1
    print(f"Wrote {len(dataset)} questions to {OUT_PATH}: {by_type}")


if __name__ == "__main__":
    main()
