import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 5500

lead_sources = ['Website', 'Referral', 'Social Media', 'Email Campaign', 'Cold Call', 'Event', 'Partner', 'Organic Search']
industries = ['Technology', 'Healthcare', 'Finance', 'Education', 'Retail', 'Manufacturing', 'Real Estate', 'Consulting', 'Media', 'Logistics']
company_sizes = ['1-10', '11-50', '51-200', '201-500', '501-1000', '1000+']
seniority_levels = ['C-Level', 'VP', 'Director', 'Manager', 'Senior', 'Junior', 'Intern']
countries = ['USA', 'UK', 'India', 'Germany', 'Canada', 'Australia', 'France', 'Brazil', 'Japan', 'UAE']
engagement_channels = ['Email', 'Phone', 'Chat', 'Video Call', 'In-Person']

source_weights = [0.25, 0.10, 0.15, 0.20, 0.08, 0.07, 0.05, 0.10]
source = np.random.choice(lead_sources, N, p=source_weights)

industry = np.random.choice(industries, N)
company_size = np.random.choice(company_sizes, N, p=[0.15, 0.20, 0.25, 0.20, 0.12, 0.08])
seniority = np.random.choice(seniority_levels, N, p=[0.05, 0.08, 0.12, 0.25, 0.25, 0.18, 0.07])
country = np.random.choice(countries, N)
preferred_channel = np.random.choice(engagement_channels, N, p=[0.35, 0.20, 0.20, 0.15, 0.10])

website_visits = np.random.poisson(lam=8, size=N)
pages_per_session = np.round(np.random.gamma(shape=2, scale=2, size=N), 1)
time_on_site_minutes = np.round(np.random.exponential(scale=5, size=N) + pages_per_session * 1.5, 1)

emails_sent = np.random.poisson(lam=6, size=N)
emails_opened = np.array([np.random.binomial(n=s, p=np.random.uniform(0.3, 0.8)) for s in emails_sent])
emails_clicked = np.array([np.random.binomial(n=o, p=np.random.uniform(0.2, 0.6)) for o in emails_opened])
email_open_rate = np.round(np.where(emails_sent > 0, emails_opened / emails_sent, 0), 3)
email_click_rate = np.round(np.where(emails_opened > 0, emails_clicked / emails_opened, 0), 3)

total_messages_sent = np.random.poisson(lam=10, size=N)
total_replies_received = np.array([np.random.binomial(n=m, p=np.random.uniform(0.1, 0.7)) for m in total_messages_sent])
reply_rate = np.round(np.where(total_messages_sent > 0, total_replies_received / total_messages_sent, 0), 3)

num_conversations = np.random.poisson(lam=4, size=N)
avg_conversation_length = np.round(np.random.gamma(shape=3, scale=2, size=N), 1)
conversation_quality_score = np.round(np.clip(np.random.normal(loc=5, scale=2, size=N), 1, 10), 1)
positive_sentiment_ratio = np.round(np.clip(np.random.beta(a=4, b=3, size=N), 0, 1), 3)

phone_calls_made = np.random.poisson(lam=2, size=N)
avg_call_duration_min = np.round(np.random.exponential(scale=5, size=N) + 1, 1)
calls_connected_rate = np.round(np.clip(np.random.beta(a=3, b=4, size=N), 0, 1), 3)

content_downloads = np.random.poisson(lam=2, size=N)
demo_requested = np.random.binomial(1, p=0.25, size=N)
pricing_page_visits = np.random.poisson(lam=1.5, size=N)
form_submissions = np.random.poisson(lam=1, size=N)
social_media_engagement = np.round(np.random.exponential(scale=3, size=N), 1)

lead_age_days = np.random.randint(1, 365, size=N)
days_since_last_activity = np.random.randint(0, 90, size=N)
num_touchpoints = website_visits + phone_calls_made + num_conversations + form_submissions
budget_mentioned = np.random.binomial(1, p=0.20, size=N)
competitor_mentioned = np.random.binomial(1, p=0.15, size=N)
next_steps_agreed = np.random.binomial(1, p=0.30, size=N)

seniority_map = {'C-Level': 10, 'VP': 8, 'Director': 7, 'Manager': 5, 'Senior': 4, 'Junior': 2, 'Intern': 1}
source_map = {'Referral': 10, 'Event': 8, 'Partner': 7, 'Website': 6, 'Organic Search': 6, 'Email Campaign': 5, 'Social Media': 4, 'Cold Call': 3}
company_size_map = {'1000+': 8, '501-1000': 7, '201-500': 6, '51-200': 5, '11-50': 3, '1-10': 2}

seniority_score = np.array([seniority_map[s] for s in seniority])
source_score = np.array([source_map[s] for s in source])
company_score = np.array([company_size_map[c] for c in company_size])

lead_score = (
    source_score * 2.5
    + seniority_score * 2.0
    + company_score * 1.5
    + reply_rate * 15
    + conversation_quality_score * 2.0
    + positive_sentiment_ratio * 8
    + email_open_rate * 5
    + email_click_rate * 5
    + np.clip(website_visits / 3, 0, 5)
    + np.clip(content_downloads * 2, 0, 8)
    + demo_requested * 12
    + pricing_page_visits * 3
    + budget_mentioned * 8
    + next_steps_agreed * 10
    + np.clip(num_touchpoints / 5, 0, 5)
    - days_since_last_activity * 0.1
    + np.random.normal(0, 3, size=N)
)

lead_score = np.round(np.clip(lead_score, 0, 100), 1)

df = pd.DataFrame({
    'lead_id': [f'LEAD-{str(i).zfill(5)}' for i in range(1, N + 1)],
    'lead_source': source,
    'industry': industry,
    'company_size': company_size,
    'seniority_level': seniority,
    'country': country,
    'preferred_channel': preferred_channel,
    'website_visits': website_visits,
    'pages_per_session': pages_per_session,
    'time_on_site_minutes': time_on_site_minutes,
    'emails_sent': emails_sent,
    'emails_opened': emails_opened,
    'emails_clicked': emails_clicked,
    'email_open_rate': email_open_rate,
    'email_click_rate': email_click_rate,
    'total_messages_sent': total_messages_sent,
    'total_replies_received': total_replies_received,
    'reply_rate': reply_rate,
    'num_conversations': num_conversations,
    'avg_conversation_length': avg_conversation_length,
    'conversation_quality_score': conversation_quality_score,
    'positive_sentiment_ratio': positive_sentiment_ratio,
    'phone_calls_made': phone_calls_made,
    'avg_call_duration_min': avg_call_duration_min,
    'calls_connected_rate': calls_connected_rate,
    'content_downloads': content_downloads,
    'demo_requested': demo_requested,
    'pricing_page_visits': pricing_page_visits,
    'form_submissions': form_submissions,
    'social_media_engagement': social_media_engagement,
    'lead_age_days': lead_age_days,
    'days_since_last_activity': days_since_last_activity,
    'num_touchpoints': num_touchpoints,
    'budget_mentioned': budget_mentioned,
    'competitor_mentioned': competitor_mentioned,
    'next_steps_agreed': next_steps_agreed,
    'lead_score': lead_score,
})

os.makedirs('data', exist_ok=True)
df.to_csv('data/leads_data.csv', index=False)

print(f"Dataset shape: {df.shape}")
print(f"\nFeature summary:")
print(f"  Categorical: lead_source, industry, company_size, seniority_level, country, preferred_channel")
print(f"  Numerical:   {len(df.select_dtypes(include=[np.number]).columns)} numeric columns")
print(f"  Target:      lead_score (0-100)")
print(f"\nLead score distribution:")
print(df['lead_score'].describe().round(2))
print(f"\nSample records:")
print(df.head(3).to_string())
print(f"\nData saved to data/leads_data.csv")
