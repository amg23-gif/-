"""
ProofGenerator — مولّد الدليل القانوني
يُنشئ وثيقة PDF تُثبت ملكية المحتوى بصورة قانونية
"""

import hashlib
import time
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from verify.extractor import VerificationResult


class ProofGenerator:
    def generate(self, result: "VerificationResult", output_path: str):
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib import colors
            from reportlab.lib.units import cm

            doc = SimpleDocTemplate(output_path, pagesize=A4)
            styles = getSampleStyleSheet()
            story = []

            title_style = ParagraphStyle(
                "Title",
                parent=styles["Title"],
                fontSize=20,
                textColor=colors.HexColor("#1a1a2e"),
                spaceAfter=20,
            )
            normal = styles["Normal"]
            normal.fontSize = 11

            story.append(Paragraph("🔐 Neural Phantom — وثيقة إثبات الملكية", title_style))
            story.append(Spacer(1, 0.5 * cm))

            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
            proof_id = hashlib.sha256(
                f"{result.owner}:{result.content_id}:{time.time()}".encode()
            ).hexdigest()[:16].upper()

            data = [
                ["الحقل", "القيمة"],
                ["رقم الدليل", proof_id],
                ["المالك", result.owner or "—"],
                ["معرّف المحتوى", result.content_id or "—"],
                ["نوع الوسائط", result.media_type],
                ["نسبة التطابق", f"{result.confidence:.1%}"],
                ["نتيجة التحقق", "✓ تطابق مؤكد" if result.is_match else "✗ لا تطابق"],
                ["تاريخ التحقق", ts],
            ]

            table = Table(data, colWidths=[6 * cm, 10 * cm])
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]))

            story.append(table)
            story.append(Spacer(1, 1 * cm))
            story.append(Paragraph(
                "هذه الوثيقة تُثبت أن البصمة العصبية غير المرئية المضمّنة في المحتوى "
                "تنتمي للمالك المذكور أعلاه. تم التحقق باستخدام المفتاح السري الخاص.",
                normal,
            ))
            doc.build(story)
            print(f"✓ الدليل القانوني محفوظ: {output_path}")

        except ImportError:
            # إذا لم يكن reportlab مثبتاً، احفظ ملف نصي
            with open(output_path.replace(".pdf", ".txt"), "w", encoding="utf-8") as f:
                f.write(f"Neural Phantom — وثيقة إثبات الملكية\n")
                f.write(f"المالك: {result.owner}\n")
                f.write(f"المحتوى: {result.content_id}\n")
                f.write(f"التطابق: {result.confidence:.1%}\n")
                f.write(f"التاريخ: {datetime.now()}\n")
