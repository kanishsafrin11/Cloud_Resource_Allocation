from flask import Flask, render_template, jsonify, request, redirect
import os
import psutil
from werkzeug.security import generate_password_hash, check_password_hash
from prediction_model import predict_demand, evaluation_metrics
from prediction.lstm_predictor import predict_lstm
users = {}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-key-change-later")


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username in users and check_password_hash(
            users[username], password
        ):
            return redirect("/dashboard")

        return "Invalid username or password!"

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        fullname = request.form.get("fullname")
        email = request.form.get("email")
        username = request.form.get("username")
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        if not password:
            return "Please enter a password!"

        if password != confirm_password:
            return "Passwords do not match!"

        users[username] = generate_password_hash(password)
        return redirect("/")

    return render_template("register.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/status")
def status():
    return jsonify({
        "project": "Cloud Resource Management",
        "status": "Running",
        "cpu_usage": 45,
        "memory_usage": 60,
        "load_balancing": "Active"
    })


@app.route("/cpu")
def cpu_monitoring():
    return render_template("cpu.html")


@app.route("/memory")
def memory_monitoring():
    return render_template("memory.html")


@app.route("/api/memory")
def memory_data():
    memory = psutil.virtual_memory()

    return jsonify({
        "total": round(memory.total / (1024 ** 3), 2),
        "used": round(memory.used / (1024 ** 3), 2),
        "percentage": memory.percent
    })


@app.route("/api/cpu")
def cpu_data():
    cpu = psutil.cpu_percent(interval=0.2)

    return jsonify({
        "cpu_usage": cpu,
        "status": "High" if cpu >= 80 else "Normal"
    })


@app.route("/api/prediction")
def prediction():
    cpu = psutil.cpu_percent(interval=0.2)
    memory = psutil.virtual_memory().percent

    value, status = predict_demand(cpu, memory)

    return jsonify({
        "predicted_demand": value,
        "status": status
    })
@app.route("/api/lstm-prediction")
def lstm_prediction():
    try:
        cpu = float(request.args.get("cpu", 50))
        memory = float(request.args.get("memory", 50))
        return jsonify(predict_lstm(cpu, memory))
    except Exception as e:
        return jsonify({"error": str(e)}), 500 

# Dynamic Resource Allocation API
@app.route("/api/allocate", methods=["POST"])
def allocate_resources():

    cpu = psutil.cpu_percent(interval=0.2)
    memory = psutil.virtual_memory().percent

    predicted_demand, prediction_status = predict_demand(
        cpu, memory
    )

    # Simulated resource allocation
    if predicted_demand >= 70 or cpu >= 70 or memory >= 80:

        level = "HIGH"
        vcpu = 4
        ram = 2048
        action = "Additional resources allocated"

    elif predicted_demand >= 40:

        level = "NORMAL"
        vcpu = 2
        ram = 1024
        action = "Standard resources allocated"

    else:

        level = "LOW"
        vcpu = 1
        ram = 512
        action = "Minimum resources allocated"

    return jsonify({
        "cpu_usage": cpu,
        "memory_usage": memory,
        "predicted_demand": predicted_demand,
        "prediction_status": prediction_status,
        "allocation_level": level,
        "allocated_vcpu": vcpu,
        "allocated_memory_mb": ram,
        "action": action,
        "mode": "Simulation"
    })


@app.route("/load-balancing")
def load_balancing():
    return render_template("load_balancing.html")
# Virtual server loads
server_loads = [20, 35, 15]

def api_load_balance():

    cpu = psutil.cpu_percent(interval=0.2)
    memory = psutil.virtual_memory().percent

    predicted_demand, prediction_status = predict_demand(cpu, memory)

    tasks = max(3, min(15, round(predicted_demand / 10)))

    # Distribute workload equally among 3 servers
    for i in range(tasks):
        server_index = i % 3
        server_loads[server_index] = min(
            100, server_loads[server_index] + 5
        )

    return jsonify({
        "servers": server_loads,
        "tasks_distributed": tasks,
        "predicted_demand": round(predicted_demand, 2),
        "prediction_status": prediction_status,
        "algorithm": "ML Prediction + Round Robin",
        "mode": "Simulation"
    })

@app.route("/performance")
def performance():
    return render_template("performance.html")


@app.route("/allocation")
def resource_allocation():
    return render_template("allocation.html")


@app.route("/auto-scaling")
def auto_scaling():
    return render_template("auto_scaling.html")

# Virtual server loads for load balancing simulation
server_loads = [20, 35, 15]

@app.route("/api/load-balance", methods=["POST"])
def api_load_balance():
    cpu = psutil.cpu_percent(interval=0.2)
    memory = psutil.virtual_memory().percent

    predicted_demand, prediction_status = predict_demand(cpu, memory)

    # Determine incoming workload using ML prediction
    tasks = max(3, min(15, round(predicted_demand / 10)))

    # Distribute tasks to the least-loaded virtual server
    for _ in range(tasks):
        lowest_server = server_loads.index(min(server_loads))
        server_loads[lowest_server] = min(
            100, server_loads[lowest_server] + 5
        )

    return jsonify({
        "servers": server_loads,
        "tasks_distributed": tasks,
        "predicted_demand": round(predicted_demand, 2),
        "prediction_status": prediction_status,
        "algorithm": "ML Prediction + Least Loaded Server",
        "mode": "Simulation"
    })



@app.route("/evaluation")
def evaluation_page():
    return render_template("evaluation.html")
@app.route("/api/evaluation")
def model_evaluation():
    return jsonify(evaluation_metrics)

if __name__ == "__main__":
 app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000))) 
