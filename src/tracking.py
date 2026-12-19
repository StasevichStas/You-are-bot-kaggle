import os
import subprocess
import dagshub
import mlflow

REPO_OWNER = "s.astapenko"
REPO_NAME = "kaggle_YouAreBot_v2"
DVC_ENDPOINT = f"https://dagshub.com/{REPO_OWNER}/{REPO_NAME}.s3"


def setup_git_identity(name: str = "Stasevich", email: str = "s.astapenko@g.nsu.ru") -> None:
    subprocess.run(["git", "config", "--global", "user.name", name], check=True)
    subprocess.run(["git", "config", "--global", "user.email", email], check=True)


def init_dagshub_mlflow(token: str | None = None, experiment: str = "kaggle") -> None:
    token = token or os.getenv("DAGSHUB_TOKEN")
    if token:
        os.environ["DAGSHUB_TOKEN"] = token
        os.environ.setdefault("MLFLOW_TRACKING_USERNAME", REPO_OWNER)
        os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", token)

    dagshub.init(repo_owner=REPO_OWNER, repo_name=REPO_NAME, mlflow=True)
    mlflow.set_experiment(experiment)


def configure_dvc_s3(token: str | None = None) -> None:
    token = token or os.environ.get("DAGSHUB_TOKEN", "")
    subprocess.run(["dvc", "remote", "add", "-d", "-f", "origin", "s3://dvc"], check=True)
    subprocess.run(["dvc", "remote", "modify", "origin", "endpointurl", DVC_ENDPOINT], check=True)
    if token:
        subprocess.run(["dvc", "remote", "modify", "origin", "--local", "access_key_id", token], check=True)
        subprocess.run(["dvc", "remote", "modify", "origin", "--local", "secret_access_key", token], check=True)