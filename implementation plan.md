# Smart Career Advisor — 11 Module Implementation Plan

---

## Current State Audit

| Component | Status | Finding |
|-----------|--------|---------|
| NLP (tokenization, etc.) | ❌ **Not used** | `skillExtractor.js` does raw string `.includes()` matching only — no tokenization, no stopwords, no lemmatization |
| SVM/RF Models | ⚠️ **Trained but unused** | `.joblib` files exist but `predict.js` uses a keyword heuristic instead |
| Ensemble Voting | ❌ **Not implemented** | `predict.js` fakes it — assigns top-1 as "SVM" and top-2 as "RF" |
| Dataset | ⚠️ **Only 970 samples** | `jobs_dataset_comprehensive.csv` — needs expansion to 10,000 |
| Job Fit % | ⚠️ **Frontend only** | UI exists in `ResumeAnalyzer.jsx` but calculation is client-side and incomplete |
| Explainability (SHAP/LIME) | ❌ **Doesn't exist** | No feature contribution analysis |
| Skill Gap | ⚠️ **Partial** | Formula logic exists in frontend but not properly validated |
| Course/Learning Recommendation | ❌ **Doesn't exist** | No KNN/cosine recommendation, no course dataset |
| Chatbot | ⚠️ **Basic menu-driven** | No LLM, no NLP intent — just hardcoded option buttons |
| Performance Eval | ⚠️ **Metrics only** | `metrics.json` has numbers but no visualization graphs |
| Mentorship + Meet | ❌ **Meeting scheduling only** | Stores meeting request in DB, no LLM mentor, no Google Meet integration |
| Database | ✅ **SQLite working** | Tables: users, profiles, resumes, predictions, meeting_requests |

---

## Module 1: Resume Skill Extraction using NLP

**Goal:** Apply proper NLP preprocessing before skill extraction

**Current problem:** `skillExtractor.js` just does `text.includes(skill)` — no NLP at all

**What to implement:**
- **Tokenization** — Split resume text into individual tokens (words)
- **Stopword Removal** — Remove common English words ("the", "and", "is")
- **Lemmatization** — Reduce words to base form ("programming" → "program", "developed" → "develop")
- **N-gram Extraction** — Detect multi-word skills ("machine learning", "deep learning")
- **TF-IDF Weighting** — Rank skills by importance (not just presence/absence)

**Files:**

#### [NEW] `backend-node/src/services/nlpProcessor.js`
- Tokenizer using `natural` npm package
- Stopword removal using `natural.stopwords`
- Lancaster/Porter stemmer or WordNet lemmatizer
- Outputs cleaned, normalized text

#### [MODIFY] [skillExtractor.js](file:///d:/HOST/R%20Project/R%20PROJECT/Project_F/SCA/Smart_Career_Advisor/backend-node/src/services/skillExtractor.js)
- Run NLP preprocessing before matching
- Add TF-IDF weight to each extracted skill
- Expand dictionary to 250+ skills
- Output: `[{ skill: "Python", frequency: 5, tfidf_weight: 0.82 }]`

**Dependency:** `npm install natural`

---

## Module 2: Career Prediction using ML (SVM + RF + Hard Voting Ensemble)

**Goal:** SVM ≥ 90% accuracy, RF ≥ 90% accuracy (Phase 1 target: 96% for RF), Hard Voting Ensemble Classifier

**Current problem:** `predict.js` doesn't use the trained joblib models at all — it's a keyword heuristic

**What to implement:**

#### [NEW] `backend-node/scripts/predict_service.py`
- Load `model_svm.joblib`, `model_rf.joblib`, `vectorizer.joblib`, `label_encoder.joblib`
- Accept skill text via command-line args
- Transform with saved TF-IDF vectorizer
- Run SVM prediction → top-3 roles + confidence
- Run RF prediction → top-3 roles + confidence
- **Hard Voting Ensemble:** `VotingClassifier(estimators=[('svm', svm), ('rf', rf)], voting='hard')`
- Output JSON: `{ svm_prediction, rf_prediction, ensemble_prediction, confidence_scores }`

#### [MODIFY] [predict.js](file:///d:/HOST/R%20Project/R%20PROJECT/Project_F/SCA/Smart_Career_Advisor/backend-node/src/routes/predict.js)
- Replace entire `predictRoles()` heuristic function
- Call `predict_service.py` via `child_process.execFile('python', [...])`
- Parse JSON output and return real ML predictions
- Keep `CAREER_ROLES` list for validation

#### [MODIFY] [train_and_evaluate.py](file:///d:/HOST/R%20Project/R%20PROJECT/Project_F/SCA/Smart_Career_Advisor/backend-node/scripts/train_and_evaluate.py)
- Add `VotingClassifier` with hard voting
- Tune SVM hyperparameters (C, kernel) to hit ≥90%
- Tune RF hyperparameters (n_estimators: 200+, max_depth) to hit ≥90%
- Save ensemble model as `model_ensemble.joblib`
- Save updated metrics with ensemble results

**Target Accuracies:**
| Model | Target |
|-------|--------|
| SVM | ≥ 90% |
| Random Forest | ≥ 90% (Phase 1: 96%) |
| Ensemble (Hard Voting) | > both individual models |

---

## Module 3: Job Fit Percentage Calculation

**Goal:** Transparent, formula-based job fit

**Formula:** `Job Fit % = (matched_skills ÷ total_required_skills) × 100`

**What to implement:**

#### [NEW] `backend-node/src/routes/jobfit.js`
- `POST /api/job-fit`
- Input: `{ user_skills: [...], target_role: "..." }`
- Load required skills for the target role from `role_requirements.json`
- Apply formula: `fit = (intersection(user_skills, required_skills).length / required_skills.length) * 100`
- Output: `{ fit_percentage, fit_level, matched_skills[], missing_skills[] }`
- Fit levels: Excellent (≥85%), Good (70-84%), Partial (50-69%), Needs Development (<50%)

#### [NEW] `backend-node/data/role_requirements.json`
- Required skills for all 97 roles (derived from `generate_dataset.py` ROLES dict)
- Structure: `{ "Data Scientist": { required: ["Python", "Pandas", ...], nice_to_have: [...] } }`

---

## Module 4: Dataset Expansion to 10,000 Samples (Balanced / SMOTE)

**Goal:** 10,000 samples, balanced dataset. If imbalanced → use SMOTE algorithm

**Current:** Only 970 samples, 97 roles (≈10 per role)

**What to implement:**

#### [MODIFY] [generate_dataset.py](file:///d:/HOST/R%20Project/R%20PROJECT/Project_F/SCA/Smart_Career_Advisor/backend-node/scripts/generate_dataset.py)
- Increase `SAMPLES_PER_ROLE` from 10 to ~103 (10,000 ÷ 97 roles)
- Add more skill variation per role (synonyms, combinations)
- Add realistic noise (random extra skills, typos)
- Ensure balanced distribution: equal samples per role

#### [NEW] `backend-node/scripts/balance_dataset.py`
- Check class distribution: `df['role'].value_counts()`
- If imbalanced → apply **SMOTE** (Synthetic Minority Oversampling TEchnique)
- `from imblearn.over_sampling import SMOTE`
- Balance to equal class sizes
- Save balanced dataset as `jobs_dataset_10k_balanced.csv`
- Report: before/after class distribution

**New dependency:** `pip install imbalanced-learn`

**Target:** 10,000 samples, ~103 per role (balanced)

---

## Module 5: Explainable Recommendation Output (SHAP / LIME)

**Goal:** When prediction result says "Cloud Engineer" or "Frontend Developer" — explain WHY using feature contribution analysis

**Techniques:** SHAP (SHapley Additive exPlanations) and/or LIME (Local Interpretable Model-agnostic Explanations)

**What to implement:**

#### [NEW] `backend-node/scripts/explain_prediction.py`
- Load trained model + vectorizer
- For a given input, run **SHAP**:
  ```
  explainer = shap.LinearExplainer(svm_model, X_train)
  shap_values = explainer.shap_values(input_vector)
  ```
- For RF, run **LIME**:
  ```
  explainer = lime.lime_tabular.LimeTabularExplainer(X_train)
  exp = explainer.explain_instance(input_vector, rf_model.predict_proba)
  ```
- Extract **top contributing features** (skills) with their contribution scores
- Output JSON:
  ```json
  {
    "predicted_role": "Cloud Engineer",
    "explanation": {
      "top_contributing_skills": [
        {"skill": "AWS", "contribution": 0.35, "direction": "positive"},
        {"skill": "Docker", "contribution": 0.22, "direction": "positive"},
        {"skill": "Kubernetes", "contribution": 0.18, "direction": "positive"}
      ],
      "reason": "Your resume strongly matches Cloud Engineer because of your AWS, Docker, and Kubernetes skills which contribute 75% to this prediction."
    }
  }
  ```

#### [MODIFY] `predict.js`
- After prediction, call `explain_prediction.py` for explainability
- Include SHAP/LIME explanation in API response

**New dependency:** `pip install shap lime`

---

## Module 6: Skill Gap Analysis

**Goal:** Verify skill gap formula works correctly: `skill_gap = required_skills - user_skills`

**Formula:** Set difference → `missing_skills = set(required_skills) - set(user_skills)`

**What to implement:**

#### [NEW] `backend-node/src/services/skillGapAnalyzer.js`
- Input: `user_skills[]` + `predicted_role`
- Load required skills for role from `role_requirements.json`
- Compute: `missing = required_skills.filter(s => !user_skills.includes(s))`
- Categorize gaps: **Critical** (core skill), **Important** (common skill), **Nice-to-have**
- Output: `{ missing_skills: [{skill, priority}], gap_count, gap_percentage }`

#### [NEW] `backend-node/src/routes/skillgap.js`
- `POST /api/skill-gap`
- Input: `{ user_skills, target_role }`
- Return structured gap analysis
- Verify formula correctness against known test cases

#### Verification
- Test: User has `["Python", "Pandas"]`, role requires `["Python", "Pandas", "NumPy", "TensorFlow", "Scikit-learn"]`
- Expected gap: `["NumPy", "TensorFlow", "Scikit-learn"]` → gap = 60%

---

## Module 7: Personalized Learning Path Recommendation (KNN / Cosine Similarity)

**Goal:** Content-based recommendation system for skill improvement — personalized learning paths below the analysis results

**Algorithm:** KNN or Cosine Similarity (TF-IDF vectorization of course descriptions)

**What to implement:**

#### [NEW] `backend-node/data/courses_dataset.json`
- **500+ courses/certifications** covering all skill areas
- Structure per entry:
  ```json
  {
    "title": "Machine Learning Specialization",
    "provider": "Coursera",
    "description": "Complete ML course covering supervised, unsupervised learning...",
    "skills_covered": ["Machine Learning", "Python", "TensorFlow"],
    "difficulty": "Intermediate",
    "duration": "3 months",
    "url": "https://coursera.org/...",
    "rating": 4.8
  }
  ```
- Sources: Coursera, Udemy, edX, Google, AWS, Microsoft certifications

#### [NEW] `backend-node/src/services/courseRecommender.js`
- **TF-IDF vectorize** all course descriptions
- For each missing skill from gap analysis:
  - Compute **cosine similarity** between skill query and all course vectors
  - OR use **KNN** (k-nearest neighbors) to find k most similar courses
- Rank by relevance score
- Generate **personalized learning path** (ordered sequence of courses)
- Output:
  ```json
  {
    "learning_path": [
      { "step": 1, "skill_to_learn": "TensorFlow", "course": {...}, "similarity_score": 0.92 },
      { "step": 2, "skill_to_learn": "Deep Learning", "course": {...}, "similarity_score": 0.88 }
    ]
  }
  ```

#### [NEW] `backend-node/src/routes/courses.js`
- `POST /api/recommend-courses`
- Input: missing skills array
- Return personalized learning path

#### Frontend
- Display learning path cards **below the analysis** in ResumeAnalyzer Step 3
- Show: course title, provider, skill covered, difficulty, link

**Dependency:** `npm install natural` (for TF-IDF + cosine similarity)

---

## Module 8: Chatbot using LLM

**Goal:** Replace the basic menu-driven chatbot with an LLM-powered conversational chatbot

**What to implement:**

#### [NEW] `backend-node/src/services/llmChatbot.js`
- Integration with LLM API (Google Gemini recommended — free tier)
- **Context-aware prompting:** System prompt includes user's analysis data
- Prompt template:
  ```
  You are a career advisor chatbot. The user's skills are: [skills].
  Their predicted career is: [role]. Their skill gaps are: [gaps].
  Answer their career-related questions helpfully.
  ```
- Handle intents: career advice, skill questions, course queries, general chat
- Conversation history tracking

#### [MODIFY] [chatbot.routes.js](file:///d:/HOST/R%20Project/R%20PROJECT/Project_F/SCA/Smart_Career_Advisor/backend-node/src/routes/chatbot.routes.js)
- Add `POST /api/chatbot/chat` — free-text LLM chat endpoint
- Keep existing `/schedule-meeting` and `/model-metrics` endpoints
- New endpoint accepts user message + context, returns LLM response

#### [MODIFY] `ChatbotWidget.jsx`
- Add free-text input mode alongside existing menu options
- Display LLM responses with typing animation
- Add chat history persistence

#### New DB table
- `chat_history`: id, user_id, user_message, bot_response, timestamp

**Dependency:** `npm install @google/generative-ai` (for Gemini)
**Env:** Add `GEMINI_API_KEY` to `.env`

---

## Module 9: Performance Evaluation (Metrics + Visualization Graphs)

**Goal:** Complete performance evaluation with metrics AND visualization graphs

**Current:** `metrics.json` has accuracy/precision/recall/F1 numbers but no graphs

**What to implement:**

#### [MODIFY] [train_and_evaluate.py](file:///d:/HOST/R%20Project/R%20PROJECT/Project_F/SCA/Smart_Career_Advisor/backend-node/scripts/train_and_evaluate.py)
- Generate **confusion matrix** for SVM, RF, and Ensemble → save as PNG
- Generate **ROC curve** (if applicable) → save as PNG
- Generate **model comparison bar chart** (accuracy, precision, recall, F1) → save as PNG
- Generate **classification report** per model → save in `metrics.json`
- Prove ensemble outperforms individual models
- Save all graphs to `backend-node/models/graphs/`

#### Enhanced `metrics.json` structure:
```json
{
  "svm_metrics": { "accuracy", "precision", "recall", "f1", "confusion_matrix", "classification_report" },
  "rf_metrics": { "accuracy", "precision", "recall", "f1", "confusion_matrix", "classification_report" },
  "ensemble_metrics": { "accuracy", "precision", "recall", "f1" },
  "graphs": ["confusion_matrix_svm.png", "confusion_matrix_rf.png", "model_comparison.png"]
}
```

#### Frontend
- Display metrics comparison table
- Show confusion matrix images
- Show model comparison chart
- Available via chatbot "View ML Metrics" option

**Dependency:** `pip install matplotlib seaborn` (for graphs)

---

## Module 10: Mentorship — LLM Conversational Guidance + Google Meet Booking

**Goal:** LLM-based mentor that provides career guidance + Google Meet booking for live sessions

**What to implement:**

#### [NEW] `backend-node/src/services/llmMentor.js`
- Separate LLM persona: "Career Mentor" (different from chatbot)
- Provides personalized, ongoing guidance based on user's full profile
- Explains system results in detail, answers follow-up questions
- Goal-setting and progress tracking conversations
- Controlled prompt engineering with ethical guardrails

#### [MODIFY] [chatbot.routes.js](file:///d:/HOST/R%20Project/R%20PROJECT/Project_F/SCA/Smart_Career_Advisor/backend-node/src/routes/chatbot.routes.js)
- Enhance `/schedule-meeting` endpoint:
  - Generate **Google Meet link** using Google Calendar API
  - Send meeting details (link, time, agenda) in response
  - Store Meet link in `meeting_requests` table

#### [NEW] `backend-node/src/services/googleMeetService.js`
- Use Google Calendar API to create events with Meet conferencing
- `npm install googleapis`
- OAuth2 or Service Account authentication
- Create meeting with: title "Career Mentoring Session", attendee email, preferred time
- Return Google Meet link

#### Environment setup
- `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI` in `.env`
- Or use a Google Service Account JSON key

**Dependency:** `npm install googleapis`

---

## Module 11: Database Connection Verification

**Goal:** Verify all database connections are working fine

**What to check:**

#### SQLite (Current)
- [database.js](file:///d:/HOST/R%20Project/R%20PROJECT/Project_F/SCA/Smart_Career_Advisor/backend-node/src/services/database.js) — check `sca.db` connection
- Verify all tables exist: `users`, `profiles`, `resumes`, `resume_skills`, `predictions`, `meeting_requests`
- Verify CRUD operations work for each table
- Add new tables needed:
  - `chat_history` (Module 8)
  - `skill_gap_results` (Module 6)
  - `learning_paths` (Module 7)

#### Connection Health Check
- Add `/api/health/db` endpoint that tests DB connection
- Verify read/write operations
- Report table counts and connection status

#### Database Migration
- Add migration for new tables
- Ensure backward compatibility

---

## New Dependencies Summary

### Node.js (npm install)
| Package | Used By | Purpose |
|---------|---------|---------|
| `natural` | Modules 1, 7 | NLP tokenization + TF-IDF + cosine similarity |
| `@google/generative-ai` | Modules 8, 10 | Gemini LLM for chatbot and mentor |
| `googleapis` | Module 10 | Google Meet link generation |

### Python (pip install)
| Package | Used By | Purpose |
|---------|---------|---------|
| `shap` | Module 5 | SHAP explainability |
| `lime` | Module 5 | LIME explainability |
| `imbalanced-learn` | Module 4 | SMOTE for dataset balancing |
| `matplotlib` | Module 9 | Performance visualization graphs |
| `seaborn` | Module 9 | Confusion matrix heatmaps |

---

## New Files Summary

| # | File | Module |
|---|------|--------|
| 1 | `src/services/nlpProcessor.js` | 1 |
| 2 | `scripts/predict_service.py` | 2 |
| 3 | `scripts/balance_dataset.py` | 4 |
| 4 | `src/routes/jobfit.js` | 3 |
| 5 | `data/role_requirements.json` | 3, 6 |
| 6 | `scripts/explain_prediction.py` | 5 |
| 7 | `src/services/skillGapAnalyzer.js` | 6 |
| 8 | `src/routes/skillgap.js` | 6 |
| 9 | `data/courses_dataset.json` | 7 |
| 10 | `src/services/courseRecommender.js` | 7 |
| 11 | `src/routes/courses.js` | 7 |
| 12 | `src/services/llmChatbot.js` | 8 |
| 13 | `src/services/llmMentor.js` | 10 |
| 14 | `src/services/googleMeetService.js` | 10 |

---

## Build Order

```mermaid
graph TD
    D4[Module 4: Dataset 10K + SMOTE] --> M2[Module 2: SVM + RF + Ensemble]
    M1[Module 1: NLP Extraction] --> M2
    M2 --> M3[Module 3: Job Fit %]
    M2 --> M5[Module 5: SHAP/LIME Explainability]
    M3 --> M6[Module 6: Skill Gap Analysis]
    M6 --> M7[Module 7: Learning Path KNN/Cosine]
    M5 --> M9[Module 9: Performance Eval + Graphs]
    M7 --> M8[Module 8: LLM Chatbot]
    M8 --> M10[Module 10: LLM Mentor + GMeet]
    M11[Module 11: DB Check] --> M1
```

**Order:** 11 → 4 → 1 → 2 → 3 → 5 → 6 → 7 → 9 → 8 → 10

---

## Verification Plan

| Module | Test |
|--------|------|
| 1 | Upload resume → verify tokenization + TF-IDF output in response |
| 2 | Predict → verify SVM ≥90%, RF ≥90%, ensemble > both |
| 3 | Job fit → verify formula with known skills vs requirements |
| 4 | Check dataset has 10,000 rows, balanced class distribution |
| 5 | Predict → verify SHAP/LIME explanation in response |
| 6 | Pass known skills → verify missing = required - user |
| 7 | Pass missing skills → verify KNN/cosine returns relevant courses |
| 8 | Send free-text message → verify LLM responds contextually |
| 9 | Run training → verify graphs generated + metrics enhanced |
| 10 | Schedule meeting → verify Google Meet link generated |
| 11 | Hit `/api/health/db` → verify all tables + connections OK |

