"""Generate the 8 realistic fictional NovaTech Solutions policy PDFs using PyMuPDF."""

from pathlib import Path
from typing import List, Tuple

import fitz  # PyMuPDF

DEMO_BANNER = "DEMONSTRATION DATA — NOVATECH SOLUTIONS (FICTIONAL ENTERPRISE POLICY)"


def _create_pdf(output_path: Path, title: str, doc_code: str, pages_content: List[Tuple[str, List[str]]]) -> None:
    doc = fitz.open()
    total_pages = len(pages_content)

    for page_idx, (section_heading, paragraphs) in enumerate(pages_content, start=1):
        page = doc.new_page(width=595, height=842)  # A4
        margin_x = 52
        usable_w = 595 - (margin_x * 2)

        # Header banner
        page.draw_rect(fitz.Rect(0, 0, 595, 42), color=None, fill=(0.94, 0.95, 0.99))
        page.insert_text(
            fitz.Point(margin_x, 25),
            DEMO_BANNER,
            fontsize=8.5,
            fontname="helv",
            color=(0.26, 0.22, 0.79),
        )
        page.insert_text(
            fitz.Point(445, 25),
            f"Doc ID: {doc_code}",
            fontsize=8.5,
            fontname="helv",
            color=(0.35, 0.38, 0.45),
        )

        y = 72
        if page_idx == 1:
            page.insert_text(
                fitz.Point(margin_x, y),
                "NovaTech Solutions",
                fontsize=11,
                fontname="helv",
                color=(0.31, 0.27, 0.90),
            )
            y += 22
            page.insert_text(
                fitz.Point(margin_x, y),
                title,
                fontsize=20,
                fontname="helv",
                color=(0.08, 0.11, 0.18),
            )
            y += 18
            page.insert_text(
                fitz.Point(margin_x, y),
                "Effective Date: January 1, 2026 | Version 2.4 | Classification: Internal Employee Policy",
                fontsize=9.5,
                fontname="helv",
                color=(0.40, 0.45, 0.52),
            )
            y += 14
            page.draw_line(
                fitz.Point(margin_x, y),
                fitz.Point(595 - margin_x, y),
                color=(0.82, 0.85, 0.90),
                width=1,
            )
            y += 24

        # Section heading
        page.insert_text(
            fitz.Point(margin_x, y),
            section_heading,
            fontsize=13,
            fontname="helv",
            color=(0.12, 0.16, 0.26),
        )
        y += 20

        for para in paragraphs:
            rect = fitz.Rect(margin_x, y, margin_x + usable_w, 780)
            # Estimate height conservatively using insert_textbox
            rc = page.insert_textbox(
                rect,
                para,
                fontsize=10.5,
                fontname="helv",
                color=(0.18, 0.22, 0.28),
                lineheight=1.45,
            )
            # Advance y based on line estimate
            approx_lines = max(1, (len(para) // 78) + para.count("\n") + 1)
            y += approx_lines * 16 + 10
            if rc < 0:
                break

        # Footer
        page.draw_line(
            fitz.Point(margin_x, 800),
            fitz.Point(595 - margin_x, 800),
            color=(0.85, 0.87, 0.91),
            width=0.8,
        )
        page.insert_text(
            fitz.Point(margin_x, 816),
            f"NovaTech Solutions — {title} (Demonstration Data)",
            fontsize=8.5,
            fontname="helv",
            color=(0.45, 0.49, 0.56),
        )
        page.insert_text(
            fitz.Point(500, 816),
            f"Page {page_idx} of {total_pages}",
            fontsize=8.5,
            fontname="helv",
            color=(0.45, 0.49, 0.56),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    doc.close()


def generate_all_sample_documents(output_dir: Path) -> List[Path]:
    """Create all 8 fictional NovaTech Solutions demonstration policy PDFs."""
    specs = [
        (
            "HR Leave Policy.pdf",
            "HR Leave Policy",
            "NT-HR-001",
            [
                (
                    "1. Purpose and Scope",
                    [
                        "NovaTech Solutions is committed to supporting employee well-being and work-life balance through transparent, equitable time-off policies.",
                        "This HR Leave Policy applies to all full-time permanent employees and probationary employees across all NovaTech office locations effective January 1, 2026.",
                        "All leave requests must be submitted through the NovaTech HRMS portal prior to taking leave, except in verified medical or personal emergencies.",
                    ],
                ),
                (
                    "2. Casual Leave and Sick Leave Entitlements",
                    [
                        "Casual Leave (CL): Full-time employees are entitled to 12 days of paid Casual Leave per calendar year, credited monthly at 1 day per month (or pro-rated for mid-year joiners).",
                        "Casual Leave Rules: Employees may take a maximum of 3 consecutive days of Casual Leave at one time. Casual Leave cannot be combined with Earned Leave and does not carry forward to the next calendar year, nor is it encashable.",
                        "Sick Leave (SL): Employees receive 10 days of paid Sick Leave annually for personal illness, recovery, or medical appointments.",
                        "Medical Certificate Requirement: Sick Leave exceeding 2 consecutive working days requires a registered medical practitioner's fitness or consultation certificate uploaded in HRMS.",
                    ],
                ),
                (
                    "3. Earned / Annual Leave & Carry-Forward",
                    [
                        "Earned Leave (EL): Permanent employees accrue 18 days of Earned Leave per calendar year (1.5 days per completed month of service) following successful completion of the 90-day probation period.",
                        "Advance Notice: Planned Earned Leave of 4 or more consecutive days must be requested at least 10 business days in advance so project teams can plan coverage.",
                        "Carry-Forward Cap: Up to 30 unused Earned Leave days may be carried forward into the following calendar year. Excess days above 30 lapse on December 31 unless approved for encashment under separation rules.",
                    ],
                ),
                (
                    "4. Parental, Bereavement & Leave Summary",
                    [
                        "Maternity Leave: Eligible female employees receive 26 weeks of paid Maternity Leave in accordance with statutory regulations.",
                        "Paternity Leave: Eligible new fathers or adoptive parents receive 15 working days of paid Paternity Leave within 6 months of the child's birth or adoption.",
                        "Bereavement Leave: Up to 5 working days of paid Bereavement Leave is granted in the event of the loss of an immediate family member.",
                        "Quick Leave Summary: Casual Leave = 12 days/year (max 3 consecutive days); Sick Leave = 10 days/year; Earned Leave = 18 days/year (carry-forward cap 30 days).",
                    ],
                ),
            ],
        ),
        (
            "Employee Attendance Policy.pdf",
            "Employee Attendance Policy",
            "NT-HR-002",
            [
                (
                    "1. Standard Working Hours & Core Collaboration Window",
                    [
                        "Standard Workweek: Full-time NovaTech Solutions employees work a 40-hour week, Monday through Friday, with standard daily shift hours from 9:30 AM to 6:30 PM (including a 1-hour lunch break).",
                        "Core Collaboration Hours: All employees—whether working in-office or on an approved Work From Home day—must be available and reachable on Slack and Microsoft Teams during core collaboration hours from 11:00 AM to 4:00 PM.",
                        "Grace Period & Punctuality: A daily arrival grace period of 15 minutes (until 9:45 AM) is permitted. More than 3 late check-ins beyond 9:45 AM in a calendar month without manager approval may trigger a punctuality review.",
                    ],
                ),
                (
                    "2. Time Tracking, Regularization & Unapproved Absence",
                    [
                        "Attendance Logging: In-office staff must badge in using their RFID employee access card. Remote staff must clock in via the NovaTech HRMS Attendance portal before 9:45 AM.",
                        "Attendance Regularization: Missed punches or client-site visits must be regularized in HRMS within 48 hours and approved by the reporting manager.",
                        "Half-Day Rules: Working fewer than 4.5 hours in a day without approved leave is recorded as a half-day absence.",
                        "Unapproved Absence: Three (3) consecutive working days of unapproved absence without notifying the reporting manager or HR is treated as unauthorized absenteeism subject to disciplinary action.",
                    ],
                ),
            ],
        ),
        (
            "Company Holiday Calendar.pdf",
            "Company Holiday Calendar",
            "NT-HR-003",
            [
                (
                    "1. Official Public Holidays (2026)",
                    [
                        "NovaTech Solutions observes 10 fixed paid public holidays and 2 optional floating holidays during the 2026 calendar year.",
                        "Fixed Paid Holidays 2026:\n- January 1 (Thursday): New Year's Day\n- January 26 (Monday): Republic Day\n- March 4 (Wednesday): Holi\n- April 3 (Friday): Good Friday\n- May 1 (Friday): International Workers' Day\n- August 15 (Saturday): Independence Day (Observed Friday, August 14)\n- October 2 (Friday): Gandhi Jayanti\n- October 20 (Tuesday): Dussehra\n- November 9 (Monday): Diwali\n- December 25 (Friday): Christmas Day",
                    ],
                ),
                (
                    "2. Floating Holidays & Weekend Observance",
                    [
                        "Floating Holidays: Every full-time employee may select up to 2 additional paid Floating Holidays per calendar year from the regional observance list in HRMS (such as Eid, Pongal, Onam, or Ganesh Chaturthi) with at least 3 business days' notice.",
                        "Critical Support Coverage: Employees in 24/7 Infrastructure or Incident Response rotations who work on a fixed company holiday receive compensatory time off (Comp-Off) valid for 60 days plus standard holiday differential pay.",
                    ],
                ),
            ],
        ),
        (
            "IT Security Guidelines.pdf",
            "IT Security Guidelines",
            "NT-SEC-004",
            [
                (
                    "1. Identity, Passwords & Multi-Factor Authentication",
                    [
                        "Password Policy: All NovaTech corporate accounts (SSO, email, Git, cloud consoles) require passphrases of at least 14 characters combining uppercase, lowercase, numbers, and symbols. Passwords must never be reused across personal and corporate accounts.",
                        "Mandatory MFA: Hardware security keys or authenticator-app Multi-Factor Authentication (MFA) are strictly mandatory for all SSO logins, VPN access, and production infrastructure.",
                        "Password Managers: Employees must store credentials exclusively in the company-provisioned 1Password Enterprise vault; storing plaintext passwords in text files, notes, or browsers is prohibited.",
                    ],
                ),
                (
                    "2. Endpoint Security, VPN & Acceptable Use",
                    [
                        "Full-Disk Encryption: All NovaTech-issued laptops must run full-disk encryption (BitLocker on Windows, FileVault on macOS) and auto-lock after 5 minutes of inactivity.",
                        "VPN Requirement: Employees working remotely or on public/hotel Wi-Fi must connect through the NovaTech WireGuard Corporate VPN before accessing internal repositories, databases, or HRMS.",
                        "Software & USB Restrictions: Only IT-approved software from the Self-Service Portal may be installed. Personal USB flash drives are blocked on corporate endpoints to prevent malware and data exfiltration.",
                    ],
                ),
                (
                    "3. Data Classification, AI Usage & Incident Reporting",
                    [
                        "Confidential Data & External AI Tools: Employees must NEVER paste proprietary source code, customer PII, credentials, or confidential financial spreadsheets into unapproved public generative AI websites.",
                        "Phishing & Security Incidents: Suspected phishing emails, lost laptops, or credential exposure must be reported immediately (within 30 minutes) to security@novatech.com or via the #sec-incidents Slack channel.",
                        "Compliance Audits: IT Security conducts quarterly device compliance checks. Non-compliant devices are automatically quarantined from corporate SSO until remediated.",
                    ],
                ),
            ],
        ),
        (
            "Employee Onboarding Handbook.pdf",
            "Employee Onboarding Handbook",
            "NT-HR-005",
            [
                (
                    "1. Welcome to NovaTech Solutions",
                    [
                        "Welcome to NovaTech Solutions! Our structured 90-day onboarding program equips new hires with tools, policy clarity, and team mentorship from Day 1.",
                        "On your first day, attend the People Operations Orientation at 10:00 AM, collect your RFID badge and encrypted laptop from IT Support, and complete mandatory security awareness training within Week 1.",
                    ],
                ),
                (
                    "2. Required Onboarding Documents Checklist",
                    [
                        "All new hires must upload verified digital copies and present originals (where applicable) of the following mandatory onboarding documents in HRMS before or on Day 1:",
                        "1. Government-Issued Photo ID (Passport, Driver's License, or National ID Card).\n2. Tax Identification Document (PAN Card / SSN / TIN equivalent).\n3. Highest Educational Degree Certificates and Academic Transcripts.\n4. Previous Employment Relieving Letter, Experience Certificate, and last 3 months' pay slips (for experienced hires).\n5. Bank Account Proof (cancelled cheque or official bank statement showing account number and IFSC/routing code for payroll setup).\n6. Two (2) recent passport-size color photographs.\n7. Signed Offer Letter and executed NovaTech Mutual Non-Disclosure Agreement (NDA).",
                    ],
                ),
                (
                    "3. 30-60-90 Day Probation & Buddy Program",
                    [
                        "Onboarding Buddy: Every new hire is paired with a peer buddy for their first 30 days to assist with engineering workflows, tools, and culture.",
                        "Probation Review: All new full-time employees undergo a 90-day probationary period with structured check-ins at Day 30, Day 60, and Day 90 led by their reporting manager.",
                    ],
                ),
            ],
        ),
        (
            "Work From Home Policy.pdf",
            "Work From Home Policy",
            "NT-HR-006",
            [
                (
                    "1. Hybrid Work Eligibility & Weekly Allowance",
                    [
                        "Hybrid Work Model: NovaTech Solutions operates a flexible hybrid model. Eligible permanent employees may work from home (WFH) up to 2 days per week (typically Tuesday and Thursday, or as agreed by team leads).",
                        "Probation Rule: New hires must complete their initial 90-day onboarding and probation period in-office (minimum 4 days/week on-site) before transitioning to the standard 2-day/week WFH schedule, unless granted a written exception by HR.",
                        "Extended Remote Work: Employees may request up to 15 cumulative working days per year of 'Work From Anywhere' (domestic locations) with VP and HR approval submitted 14 days ahead.",
                    ],
                ),
                (
                    "2. Approval Workflow, Workspace & Security",
                    [
                        "Advance Scheduling: Planned WFH days must be logged in the HRMS Hybrid Calendar at least 24 hours in advance and approved by the reporting manager.",
                        "Workspace & Connectivity: Employees working from home must maintain a quiet, ergonomic workspace with reliable broadband internet (minimum 25 Mbps) and keep their camera on during team standups and client calls.",
                        "Security Compliance: Corporate VPN must remain active during all WFH hours, and confidential work must not be viewed in public spaces such as cafes or airports without a privacy screen.",
                    ],
                ),
            ],
        ),
        (
            "Employee Code of Conduct.pdf",
            "Employee Code of Conduct",
            "NT-CMP-007",
            [
                (
                    "1. Ethics, Respect & Anti-Harassment",
                    [
                        "Professional Integrity: NovaTech Solutions expects every employee, contractor, and leader to uphold honesty, fairness, and mutual respect in all internal and client interactions.",
                        "Zero Tolerance for Harassment: NovaTech maintains a strict zero-tolerance policy toward workplace harassment, discrimination, bullying, or retaliation based on gender, age, religion, race, disability, or sexual orientation.",
                        "Reporting Channels: Concerns may be reported confidentially to People Operations (ethics@novatech.com) or the Internal Complaints Committee without fear of retaliation.",
                    ],
                ),
                (
                    "2. Conflicts of Interest, Gifts & Confidentiality",
                    [
                        "Conflicts of Interest: Employees must disclose any outside employment, board memberships, or financial interests in vendors or competitors to Compliance within 10 business days.",
                        "Gifts and Hospitality: Employees may not accept gifts, cash equivalents, or hospitality exceeding ₹3,000 ($35 USD) in value from any vendor, partner, or prospective client.",
                        "Intellectual Property & Confidentiality: All software, designs, inventions, and client deliverables created during employment belong to NovaTech Solutions and remain strictly confidential after separation.",
                    ],
                ),
            ],
        ),
        (
            "Training and Development Policy.pdf",
            "Training and Development Policy",
            "NT-LD-008",
            [
                (
                    "1. Annual Learning Stipend & Dedicated Upskilling Hours",
                    [
                        "Annual L&D Budget: Every full-time NovaTech employee who has completed probation is eligible for an annual Learning & Development stipend of ₹50,000 (or $1,000 USD for international offices) per fiscal year.",
                        "Dedicated Learning Time: Employees are encouraged to dedicate up to 40 hours per year (approximately 3 hours per month) during regular work hours toward approved technical courses, leadership workshops, and certification prep.",
                        "Eligible Expenses: Covered expenses include accredited online courses (Coursera, Udemy Business, Pluralsight), cloud/AI certification exam fees (AWS, GCP, Azure, Kubernetes), technical books, and approved industry conferences.",
                    ],
                ),
                (
                    "2. Approval, Reimbursement & Knowledge Sharing",
                    [
                        "Pre-Approval: Courses or conferences exceeding ₹10,000 ($150 USD) require manager pre-approval in the Learning Portal prior to purchase.",
                        "Reimbursement Process: Exam vouchers and course receipts must be submitted via the Finance Expense Portal within 30 days of completion, accompanied by a passing score report or certificate of completion.",
                        "Internal Knowledge Sharing: Employees sponsored for major conferences or certifications are encouraged to host a 30-minute 'NovaTech Brown-Bag Tech Talk' to share key learnings with peers.",
                    ],
                ),
            ],
        ),
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []
    for filename, title, code, pages in specs:
        target = output_dir / filename
        _create_pdf(target, title=title, doc_code=code, pages_content=pages)
        created.append(target)
    return created


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "sample_documents"
    files = generate_all_sample_documents(out_dir)
    for f in files:
        print(f"Generated: {f}")
