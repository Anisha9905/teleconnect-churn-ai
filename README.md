**TeleConnect – Customer Churn Prediction with Live API & Drift Monitoring**

This project is a complete end-to-end churn prediction system for a telecom company.
It doesn’t just build a model and stop there — it actually behaves like a real production system:

It predicts whether a customer will churn

It exposes a real-time FastAPI endpoint

It keeps an eye on the data to see if the model is getting outdated

It has an “AI Drift Agent” that decides whether we should retrain the model

The goal was to build something that feels practical and close to how things work in real companies, not just another Jupyter Notebook ML project.

**Why This Project Exists**

Telecom companies lose a lot when users leave their service.
If we can predict which customers are at risk, we can:

give discounts

offer better plans

improve support

and most importantly… stop losing users

But models don’t stay smart forever. Customer behavior changes.
So this system doesn’t just predict churn — it also checks whether the model is still reliable.

**What This System Can Do**

**🔹 Machine Learning**

Trained on the Telco Customer Churn dataset

Logistic Regression model wrapped inside a proper sklearn pipeline

Handles preprocessing, missing values and class imbalance

Saved as a reusable production model (model.pkl)

**🔹 FastAPI Backend**

The system runs as a backend service with:

**/predict-churn** → Predict if a user will churn

**/health** → Shows model + system status

Logs every request so you know what’s happening

**🔹 Data Drift Monitoring**

Uses Evidently AI to detect:

whether the incoming user data has changed too much

if the model is seeing completely different types of customers now

Basically, it answers:

“Is this model still trustworthy?”

**🔹 AI Drift Agent**

Instead of a human deciding what to do, an AI Agent checks drift score and decides:

**NO_ACTION** → Everything is fine

**MONITOR** → Something is changing, keep an eye

**RETRAIN** → Things are bad, model is outdated

The decision gets saved and shown in /health.

So yes, the project has a bit of MLOps flavour 😎

**Project Structure**

app/                 FastAPI backend

agent/               AI drift decision agent

monitoring/          Drift monitoring scripts

model/               Trained churn model

data/                Reference dataset

logs/                System + request logs

**Tech Used**

Python

FastAPI

scikit-learn

Pandas

Evidently AI

Joblib

Uvicorn

**How To Run The Project**

**1.Install Dependencies**

  pip install -r requirements.txt
  
If Evidently complains about NumPy, run:

  pip install "numpy<2"

**2.Start the API**

  uvicorn app.main:app --reload --port 8080
  
Open your browser:

Swagger Docs:

  http://127.0.0.1:8080/docs

**3.Test Churn Prediction**

  In Swagger → open /predict-churn → click “Try it out”

**4.Check System Health**

  http://127.0.0.1:8080/health
  
This shows:

whether the model is active

number of requests served

last drift action

**5.Simulate Data Drift**

run:
  python monitoring/trigger_drift.py
  
This mimics real production drift.

**6.Let AI Agent Take Decision**

run:

  python agent/drift_agent.py
  
It will:

read drift

decide action

update system health

**7.Check Health Again**

Reload /health

**Why I’m Proud of This Project**

This project was built with the intention of learning how real AI systems work, not just ML theory.

It includes:

backend engineering

ML pipeline thinking

monitoring mindset

basic MLOps concepts

and clean structure

It’s something that could actually evolve into a real production system with a bit more work.



**Made By**

**Anisha Rao**

Interested in:

ML Engineering

Backend Systems

AI Agents

Data Engineering

**If you’d like to discuss this project or collaborate, feel free to reach out 😊**
