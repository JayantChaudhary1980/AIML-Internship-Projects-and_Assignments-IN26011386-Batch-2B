# AIML Internship Projects and Assignments

## Student Details

| Field | Details |
|---|---|
| Name | Jayant Chaudhary |
| Application No. | IN26011386 |
| Registration No. | 23BCE10085 |
| University | VIT Bhopal University |
| Internship | AI/ML Internship – Batch 2(B) (6:00 PM – 8:00 PM) |
| Submitted To | Prof. Nishant Shrivastava |

---

## Submitted Assignments and Projects (Required)

These are the 9 core deliverables submitted as part of the internship:

| # | Project | Description | Live Link |
|---|---|---|---|
| 1 | Income_Prediction_Assignment | Adult Census Income Classification using ML | — |
| 2 | CNN_Image_Classification_CIFAR10 | Image classification using CNN on CIFAR-10 | — |
| 3 | Face_Recognition_CNN | Face recognition using CNN in the wild (LFW Dataset) | — |
| 4 | Cancer_Detection_MRI | Brain tumor / cancer classification from MRI images | — |
| 5 | CartPole_RL | RL agent training using PPO on CartPole-v1 | — |
| 6 | LunarLander_RL | RL agent training using PPO on LunarLander-v2 | — |
| 7 | Movie_Recommendation_System | Collaborative filtering recommendation system | https://movie-recommendation-system-0gvv.onrender.com |
| 8 | End-to-End-Render-Deployment-Project | House price prediction deployed on Render | https://end-to-end-render-deployment-project.onrender.com |
| 9 | RAG_Chatbot_CapStone_Project | RAG-powered document Q&A chatbot (Capstone) | https://rag-chatbot-k2vi.onrender.com |

---

## Additional Projects (Practice / Extra)

Built alongside the core assignments for extra practice and deployment experience:

| Project | Description | Live Link |
|---|---|---|
| Student_PassFail_Predictor | Student pass/fail prediction web app | https://student-passfail-predictor.onrender.com |
| Iris_API | Iris classification REST API with Docker | https://iris-ml-api-gyqn.onrender.com |
| NLP_Chatbot | Rule-based NLP chatbot with sentiment analysis | https://nlp-chatbot-sentiment.onrender.com |

---

## Tech Stack

**Languages & Frameworks:** Python, Flask
**ML / DL:** TensorFlow, Scikit-learn, Stable Baselines3, Gymnasium
**NLP / RAG:** FAISS, Groq API
**Deployment & Tools:** Docker, Render, GitHub

---

## Repository Structure

Each project folder is self-contained and includes:

- `main.py` / `app.py` — source code / application entry point
- `requirements.txt` — Python dependencies
- `README.md` — project-specific documentation
- Additional folders (`templates/`, `static/`, `model/`, `dataset/`) as needed per project

```
AIML-Internship-Projects-and_Assignments-IN26011386-Batch-2B/
├── Income_Prediction_Assignment/
├── CNN_Image_Classification_CIFAR10/
├── Face_Recognition_CNN/
├── Cancer_Detection_MRI/
├── CartPole_RL/
├── LunarLander_RL/
├── Movie_Recommendation_System/
├── End-to-End-Render-Deployment-Project/
├── RAG_Chatbot_CapStone_Project/
├── Student_PassFail_Predictor/
├── Iris_API/
├── NLP_Chatbot/
└── README.md
```

---

## How to Run a Project Locally

```bash
cd <project-folder>
pip install -r requirements.txt
python app.py    # or main.py, depending on the project
```

Refer to each project's individual README for project-specific setup instructions (environment variables, dataset downloads, etc.).

---

## Notes

- Large trained model files and generated artifacts (vector stores, uploaded documents, datasets) are excluded from version control via `.gitignore` to keep the repository lightweight.
- Live deployments are hosted on Render's free tier and may take a few seconds to spin up on first request after periods of inactivity.
