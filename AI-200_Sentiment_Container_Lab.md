# AI-200 Hands-on Lab: Deploy a Sentiment Analysis Model in an Azure Container

**Course:** AI-200: Develop AI Cloud Solutions on Azure  
**Lab duration:** 40–60 minutes  
**Level:** Beginner  
**Deployment:** Azure Container Registry (ACR) + Azure Container Apps  
**Tools:** Azure Portal, Azure Cloud Shell (Bash), Python, FastAPI, scikit-learn

> **Lab goal:** Build a small machine-learning inference API, package it as a container image in Azure, deploy it to a public HTTPS endpoint, and test predictions. This is a teaching model, not a production-quality sentiment classifier.

## Learning objectives

By the end of this lab, you can:

1. Explain the difference between a **container image**, a **container registry**, and a **running container**.
2. Create a basic text classification model using Python and scikit-learn.
3. Wrap the model in a REST API using FastAPI.
4. Build and push an image using **ACR Tasks**, without local Docker.
5. Deploy and test the image using Azure Container Apps.
6. Identify common deployment problems and remove resources after the lab.

## Architecture

```text
Sample text + labels
        |
        v
scikit-learn classifier + FastAPI (app.py)
        |
        v
Dockerfile --> ACR Tasks (cloud build)
                         |
                         v
                Azure Container Registry
                         |
                         v
                  Azure Container Apps
                         |
                         v
              HTTPS /docs and POST /predict
```

## Prerequisites

- An Azure subscription where you can create a resource group, Azure Container Registry, and Azure Container Apps.
- Permissions to deploy resources and configure the container app to pull images from the registry. Your instructor may provide a prepared resource group and registry.
- A browser and access to [Azure Portal](https://portal.azure.com).
- Use **Azure Cloud Shell > Bash**. No local Docker installation is needed.
- Be aware that Azure resources may incur charges. Use instructor-approved subscription and region.

> **Naming note:** ACR names must be globally unique. The commands below generate a random suffix. Use the *same Cloud Shell session* or restore the variable values if you reconnect.

---

## Task 1: Prepare the project (10 minutes)

### 1.1 Open Cloud Shell

1. Sign in to [Azure Portal](https://portal.azure.com).
2. Select the **Cloud Shell** icon in the top toolbar.
3. Select **Bash** and complete any initial storage or session setup.
4. Run:

```bash
mkdir -p ~/ai200-demo
cd ~/ai200-demo
```

### 1.2 Create the model and API

Paste this whole block into Cloud Shell:

```bash
cat > app.py <<'PY'
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = FastAPI(title="AI-200 Sentiment AI Demo", version="1.0")

texts = [
    "This product is excellent",
    "I love this service",
    "Amazing experience",
    "Very happy with the result",
    "This product is terrible",
    "I hate this service",
    "Awful experience",
    "Very disappointed with the result",
]
labels = [
    "positive", "positive", "positive", "positive",
    "negative", "negative", "negative", "negative",
]

vectorizer = CountVectorizer()
features = vectorizer.fit_transform(texts)
model = MultinomialNB()
model.fit(features, labels)

class TextInput(BaseModel):
    text: str = Field(min_length=1, max_length=1000)

@app.get("/")
def home():
    return {"message": "AI-200 Sentiment Model Running"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: TextInput):
    features = vectorizer.transform([data.text])
    prediction = model.predict(features)[0]
    return {"input": data.text, "sentiment": str(prediction)}
PY
```

**What this code does:** `CountVectorizer` converts text to word counts; `MultinomialNB` learns a simple classification rule from eight labeled sentences. The model is trained at application startup. It is not pre-trained or saved to disk.

### 1.3 Create the dependency file

```bash
cat > requirements.txt <<'EOF'
fastapi>=0.115,<1
uvicorn>=0.30,<1
scikit-learn>=1.5,<2
EOF
```

### 1.4 Create the Dockerfile

```bash
cat > Dockerfile <<'EOF'
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
EOF
```

### 1.5 Exclude unnecessary files

```bash
cat > .dockerignore <<'EOF'
.git
__pycache__/
*.pyc
.env
.venv/
EOF
```

Check your project:

```bash
ls -la
```

**Checkpoint 1:** You can see `app.py`, `requirements.txt`, `Dockerfile`, and `.dockerignore`.

**Think:** Why must the API listen on `0.0.0.0` rather than only `127.0.0.1` inside a container?

---

## Task 2: Create Azure resources (5–10 minutes)

Choose an instructor-approved Azure region. The example uses `centralindia`; availability and policy restrictions may require another region.

```bash
RG=rg-ai200-demo
LOCATION=centralindia
ACR=ai200acr$RANDOM$RANDOM

echo "Resource group: $RG"
echo "Region: $LOCATION"
echo "Registry: $ACR"

az group create --name "$RG" --location "$LOCATION"

az acr create \
  --resource-group "$RG" \
  --name "$ACR" \
  --sku Basic
```

> **Shared classroom subscription:** Your instructor should assign a unique resource group per student, for example `rg-ai200-vivek01`, to avoid conflicts. Change `RG` before running the commands.

**Checkpoint 2:** The Azure Portal shows a container registry in your resource group.

---

## Task 3: Build and publish the container image (5–10 minutes)

From the project folder, run:

```bash
cd ~/ai200-demo
az acr build --registry "$ACR" --image sentiment-ai:v1 .
```

This sends the build context to Azure, runs the Dockerfile in ACR Tasks, and pushes the image to your registry.

Verify the repository and tag:

```bash
az acr repository list --name "$ACR" --output table
az acr repository show-tags \
  --name "$ACR" \
  --repository sentiment-ai \
  --output table
```

**Expected repository:** `sentiment-ai`  
**Expected tag:** `v1`

The full image name is:

```text
<your-registry-name>.azurecr.io/sentiment-ai:v1
```

**Checkpoint 3:** ACR shows `sentiment-ai` with tag `v1`.

**Think:** Is the image already running after `az acr build`? Why or why not?

---

## Task 4: Deploy to Azure Container Apps (10–15 minutes)

Use the Azure Portal so you can observe the deployment settings.

1. Search for **Container Apps** and select **Create**.
2. Select the same **subscription** and **resource group**.
3. Name the app `ai200-sentiment-app` (or use a unique name if sharing a resource group).
4. Create or select a **Container Apps environment** in a supported region.
5. In the container/image configuration, select **Azure Container Registry** as the image source.
6. Choose your registry, repository `sentiment-ai`, and tag `v1`.
7. For a private registry, configure a **managed identity** with the appropriate image-pull permission. If your lab environment uses a different approved authentication method, follow your instructor's guidance. Do not paste registry passwords into code.
8. Enable **Ingress** and allow **external** traffic.
9. Set the **target port** to `8000` and use HTTP ingress.
10. For a low-traffic demonstration, use the smallest available CPU/memory configuration suitable for the image. Set the minimum replicas to `0` if permitted; allow at least one maximum replica.
11. Select **Review + create**, then **Create**.
12. After deployment, open the container app and copy its **Application URL**.

> **Important:** The image must be successfully pulled from the private registry. If the portal reports a registry authentication or permission error, check the identity assignment and registry pull role before proceeding. Registry authorization options vary by registry configuration and Azure policy.

**Checkpoint 4:** The container app is ready and has an HTTPS application URL. The first request may take longer if the app has scaled to zero.

---

## Task 5: Test the deployed AI API (5–10 minutes)

### 5.1 Health check

Open the app's root URL:

```text
https://<your-app-hostname>/
```

Expected JSON:

```json
{"message": "AI-200 Sentiment Model Running"}
```

You can also open `/health` to see `{"status":"ok"}`.

### 5.2 Use the interactive API documentation

Open:

```text
https://<your-app-hostname>/docs
```

1. Expand **POST /predict**.
2. Select **Try it out**.
3. Enter:

```json
{"text": "I love this product"}
```

4. Select **Execute**.
5. Observe the returned sentiment.

Try another request:

```json
{"text": "This product is terrible"}
```

**Example response shape:**

```json
{
  "input": "This product is terrible",
  "sentiment": "negative"
}
```

> **Model limitation:** The classifier was trained on only eight short examples. Do not assume every new sentence will be classified correctly. The purpose is to demonstrate the container deployment lifecycle, not model accuracy.

### 5.3 Optional: Test from Cloud Shell

Replace the URL with your own application URL:

```bash
APP_URL="https://<your-app-hostname>"
curl -sS -X POST "$APP_URL/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"Amazing experience"}'
```

**Checkpoint 5:** You received a JSON prediction from the deployed HTTPS endpoint.

---

## Task 6: Version the model (optional, 10 minutes)

1. Add a few new labeled training examples to `texts` and corresponding entries to `labels` in `app.py`.
2. Rebuild with a new image tag:

```bash
cd ~/ai200-demo
az acr build --registry "$ACR" --image sentiment-ai:v2 .
```

3. In the Azure Portal, open your Container App and update the container image tag to `v2`, creating a new revision as appropriate.
4. Retest `/predict` and compare results.

**Discussion:** Why is an immutable version tag more useful than overwriting `latest` when troubleshooting a deployment?

---

## Troubleshooting

| Symptom | Likely cause | What to check |
|---|---|---|
| ACR build fails at `pip install` | Dependency resolution or temporary network issue | Review the ACR build log; check package names and versions. |
| Registry name unavailable | ACR name already taken globally | Generate another registry name and rerun `az acr create`. |
| Image pull failure | Registry authentication or missing permission | Check managed identity, registry permissions, repository, and tag. |
| Container starts then fails | Python error or insufficient resources | Check **Container App > Logs** and the revision status. |
| HTTP 404 on `/predict` | Wrong path or method | Use **POST** `/predict`; `/docs` shows the API contract. |
| HTTP 422 | Invalid or missing JSON field | Send `{"text":"your sentence"}` with the JSON content type. |
| Endpoint unreachable | Ingress disabled or incorrect target port | Enable external ingress and set target port `8000`. |
| First request is slow | Scale-to-zero cold start | Wait briefly, then retry and review logs. |

## Knowledge check

1. What is stored in Azure Container Registry: source code, a running container, or a container image?
2. What does `EXPOSE 8000` communicate in the Dockerfile? Does it publish a public endpoint by itself?
3. Why does the container app need access to the registry?
4. What is the difference between a model prediction and a model training operation in this lab?
5. Why is `v2` a better tag for a changed image than silently replacing `v1`?
6. What would you change before using this API in production (security, testing, model quality, observability, and dependencies)?

## Submission checklist

- [ ] Screenshot of the ACR repository showing `sentiment-ai:v1`.
- [ ] Screenshot of the Container App overview with the application status and URL (hide sensitive information).
- [ ] Screenshot of a successful `/predict` response in `/docs`.
- [ ] Short answers to the six knowledge-check questions.
- [ ] Confirmation that lab resources were deleted or handed back to the instructor.

## Cleanup (required)

**Warning:** The following command deletes the entire resource group and all resources inside it. Run it **only** if the group was created exclusively for your lab and your instructor approves.

```bash
az group delete --name "$RG" --yes
```

If you used a shared resource group, **do not delete it**. Ask your instructor which individual resources to remove.

## Further reading

- [AI-200 study guide](https://learn.microsoft.com/en-us/credentials/certifications/resources/study-guides/ab-200)
- [Build a container image using ACR Tasks](https://learn.microsoft.com/en-us/azure/container-registry/container-registry-quickstart-task-cli)
- [Deploy an existing image to Azure Container Apps](https://learn.microsoft.com/en-us/azure/container-apps/get-started-existing-container-image)

---

**Lab complete:** You created a small AI model, built a container image in Azure, deployed the API, and tested inference over HTTPS.
