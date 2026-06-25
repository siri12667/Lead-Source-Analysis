from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

prs = Presentation()

slides_content = [
("Lead Source Analysis",
"A Machine Learning Approach to Identifying High-Converting Lead Sources"),

("Problem Statement",
"""Marketing generates leads from multiple channels.

Not all lead sources produce quality leads.

Sales teams spend time on low-converting leads.

Goal:
Predict conversion probability and identify the highest-performing lead sources."""),

("Machine Learning Lifecycle",
"""1. Problem Definition
2. Data Collection
3. EDA & Visualization
4. Data Preprocessing
5. Feature Engineering
6. Model Training
7. Insights & Recommendations"""),

("Problem Definition",
"""Inputs:
• Lead Source
• Lead Origin
• Website Visits
• Time Spent on Website
• Lead Score

Output:
• Conversion Status"""),

("Data Collection",
"""Rows: 9000+
Features: 35+
Target Variable: Converted"""),

("EDA & Visualization",
"""• Lead Source Distribution
• Conversion Analysis
• Correlation Analysis
• Website Visit Trends"""),

("Lead Source Performance",
"""Referral → 45%
LinkedIn → 35%
Organic Search → 30%
Website → 25%
Google Ads → 18%"""),

("Data Preprocessing",
"""• Missing Value Handling
• Label Encoding
• Feature Scaling
• Train-Test Split"""),

("Model Selection",
"""• Logistic Regression
• Decision Tree
• Random Forest
• XGBoost"""),

("Training & Evaluation",
"""Random Forest Accuracy → 89%

XGBoost Accuracy → 91%

ROC-AUC Score → 0.95"""),

("Feature Importance",
"""1. Lead Source
2. Lead Score
3. Website Visits
4. Time Spent on Site"""),

("Insights & Recommendations",
"""• Increase Referral Marketing Budget
• Expand LinkedIn Campaigns
• Improve Google Ads Targeting
• Focus on High-Converting Channels"""),

("Thank You",
"Questions & Answers")
]

for i, (title_text, content_text) in enumerate(slides_content):

    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Dark Background
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(15, 23, 42)

    # Title
    title_box = slide.shapes.add_textbox(
        Inches(0.5), Inches(0.3), Inches(8), Inches(0.6)
    )

    title_frame = title_box.text_frame
    title_frame.text = title_text

    title_para = title_frame.paragraphs[0]
    title_para.font.size = Pt(24)
    title_para.font.bold = True
    title_para.font.color.rgb = RGBColor(0, 255, 255)

    # Content Card
    card = slide.shapes.add_shape(
        1,
        Inches(0.6),
        Inches(1.2),
        Inches(8.5),
        Inches(3.5)
    )

    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor(30, 41, 59)

    # Content
    content_box = slide.shapes.add_textbox(
        Inches(0.8),
        Inches(1.4),
        Inches(8),
        Inches(3)
    )

    content_frame = content_box.text_frame
    content_frame.text = content_text

    for para in content_frame.paragraphs:
        para.font.size = Pt(16)
        para.font.color.rgb = RGBColor(255, 255, 255)

    # Slide Number Button
    btn = slide.shapes.add_shape(
        1,
        Inches(8.8),
        Inches(0.2),
        Inches(0.5),
        Inches(0.4)
    )

    btn.fill.solid()
    btn.fill.fore_color.rgb = RGBColor(0, 200, 255)
    btn.text = str(i + 1)

prs.save("Lead_Source_Analysis_Professional.pptx")

print("Professional 13-Slide PPT Created Successfully!")