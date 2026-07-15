import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# reportlab의 UnicodeCIDFont(예: HYSMyeongJo-Medium)는 실제 글리프를 PDF에 임베드하지
# 않고 뷰어에 해당 폰트가 설치되어 있길 기대하는 참조 방식이라, 대부분의 PDF 뷰어에서
# 한글이 빈 칸으로 보인다(텍스트 레이어는 정상이라 복사/검색은 되지만 화면엔 안 보임).
# 실제 트루타입 폰트를 임베드해야 어떤 뷰어에서도 보이므로, matplotlib 차트에도 이미
# 쓰고 있는 맑은 고딕(Windows 기본 설치 폰트)을 그대로 재사용해 임베드한다.
_FONT_NAME = "MalgunGothic"
_FONT_PATH = r"C:\Windows\Fonts\malgun.ttf"
pdfmetrics.registerFont(TTFont(_FONT_NAME, _FONT_PATH))

MODE_LABEL_KR = {"participant": "참여자 선택", "csv": "CSV 일괄 업로드", "wav": "WAV 음성 업로드"}


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("KrTitle", parent=base["Title"], fontName=_FONT_NAME, fontSize=18, spaceAfter=12),
        "h2": ParagraphStyle("KrH2", parent=base["Heading2"], fontName=_FONT_NAME, fontSize=13, spaceBefore=14, spaceAfter=6),
        "body": ParagraphStyle("KrBody", parent=base["BodyText"], fontName=_FONT_NAME, fontSize=10, leading=14),
        "small": ParagraphStyle("KrSmall", parent=base["BodyText"], fontName=_FONT_NAME, fontSize=8, textColor=colors.grey),
    }


def _table(rows, col_widths=None):
    t = Table(rows, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), _FONT_NAME),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f0f0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def build_pdf(payload: dict) -> bytes:
    styles = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        topMargin=20 * mm, bottomMargin=20 * mm, leftMargin=18 * mm, rightMargin=18 * mm,
    )
    story = []

    story.append(Paragraph("COVID-19 음성 분류 추론 결과 보고서", styles["title"]))

    meta_rows = [
        ["모델명", payload.get("model_name", "-")],
        ["추론 모드", MODE_LABEL_KR.get(payload.get("mode"), payload.get("mode", "-"))],
        ["생성일시", payload.get("generated_at") or "-"],
    ]
    if payload.get("participant_id"):
        meta_rows.append(["참여자 ID", payload["participant_id"]])
    story.append(_table(meta_rows, col_widths=[110, 300]))
    story.append(Spacer(1, 10))

    mode = payload.get("mode")

    if mode in ("participant", "wav"):
        story.append(Paragraph("예측 결과", styles["h2"]))
        pred_rows = [["항목", "값"], ["예측 라벨", str(payload.get("predicted_label", "-"))]]
        if payload.get("actual_label") is not None:
            pred_rows.append(["실제 라벨", str(payload.get("actual_label"))])
            pred_rows.append(["정답 여부", "정답" if payload.get("correct") else "오답"])
        story.append(_table(pred_rows, col_widths=[110, 300]))
        story.append(Spacer(1, 8))

        probabilities = payload.get("probabilities") or {}
        if probabilities:
            story.append(Paragraph("클래스별 확률", styles["h2"]))
            prob_rows = [["클래스", "확률"]]
            for cls, p in sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True):
                prob_rows.append([cls, f"{p:.3f}"])
            story.append(_table(prob_rows, col_widths=[220, 190]))
            story.append(Spacer(1, 8))

        info = payload.get("participant_info") or payload.get("demographics")
        if info:
            story.append(Paragraph("참여자/입력 정보", styles["h2"]))
            info_rows = [["항목", "값"]] + [[k, str(v)] for k, v in info.items()]
            story.append(_table(info_rows, col_widths=[110, 300]))
            story.append(Spacer(1, 8))

        features = payload.get("extracted_features_nonzero")
        if features:
            story.append(Paragraph("추출된 특징 (0이 아닌 값, 상위 20개)", styles["h2"]))
            items = list(features.items())[:20]
            feat_rows = [["특징", "값"]] + [[k, f"{v:.4f}"] for k, v in items]
            story.append(_table(feat_rows, col_widths=[280, 130]))
            if len(features) > 20:
                story.append(Spacer(1, 4))
                story.append(Paragraph(f"(전체 {len(features)}개 중 상위 20개만 표시)", styles["small"]))

    elif mode == "csv":
        story.append(Paragraph("일괄 추론 요약", styles["h2"]))
        summary_rows = [["항목", "값"], ["처리 건수", str(payload.get("row_count", "-"))]]
        if payload.get("accuracy") is not None:
            summary_rows.append(["정확도", f"{payload['accuracy']:.1%}"])
        story.append(_table(summary_rows, col_widths=[110, 300]))
        story.append(Spacer(1, 8))

        dist = payload.get("prediction_distribution") or {}
        if dist:
            story.append(Paragraph("예측 결과 분포", styles["h2"]))
            dist_rows = [["예측 클래스", "건수"]] + [[k, str(v)] for k, v in dist.items()]
            story.append(_table(dist_rows, col_widths=[220, 190]))
            story.append(Spacer(1, 8))

        results = payload.get("results") or []
        if results:
            story.append(Paragraph(f"상세 결과 (상위 {min(30, len(results))}건)", styles["h2"]))
            cell_style = ParagraphStyle("KrCell", parent=styles["body"], fontSize=8, leading=10)
            cols = ["id", "predicted", "actual", "match"]
            rows = [cols] + [
                [Paragraph(str(r.get(c, "")), cell_style) for c in cols] for r in results[:30]
            ]
            story.append(_table(rows, col_widths=[110, 130, 150, 70]))
            if len(results) > 30:
                story.append(Spacer(1, 4))
                story.append(Paragraph(f"(전체 {len(results)}건 중 상위 30건만 표시)", styles["small"]))

    story.append(Spacer(1, 16))
    story.append(Paragraph(
        "본 보고서는 데모/연구 목적의 자동 생성 결과이며 의학적 진단으로 사용될 수 없습니다.",
        styles["small"],
    ))

    doc.build(story)
    return buf.getvalue()
