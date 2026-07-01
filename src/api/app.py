from flask import Flask, request, jsonify
import joblib
import numpy as np
import logging
import os
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO, format='{"timestamp":"%(asctime)s","level":"%(levelname)s","message":"%(message)s"}')
logger = logging.getLogger(__name__)
app = Flask(__name__)
models = {}

REQUIRED_FIELDS = ['LIMIT_BAL','AGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6','BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6','PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']

FEATURE_ORDER = ['ID','LIMIT_BAL','AGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6','BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6','PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6','SEX_2','EDUCATION_1','EDUCATION_2','EDUCATION_3','EDUCATION_4','EDUCATION_5','EDUCATION_6','MARRIAGE_1','MARRIAGE_2','MARRIAGE_3']

def load_models():
    for v,p in [('v1','models/credit_default_model.pkl'),('v2','models/credit_default_model_v2.pkl')]:
        if os.path.exists(p):
            models[v] = joblib.load(p)
            logger.info(f'Model {v} loaded')

def prepare_features(d):
    return np.array([[float(d.get(f,0)) for f in FEATURE_ORDER]], dtype=float)

load_models()

@app.route('/health')
def health():
    return jsonify({'status':'healthy','timestamp':datetime.now(timezone.utc).isoformat(),'models_loaded':list(models.keys()),'service_version':'1.0.0'})

@app.route('/predict', methods=['POST'])
def predict():
    rid = datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')
    try:
        d = request.get_json()
        if not d or 'client_data' not in d:
            return jsonify({'error':'no data','request_id':rid}),400
        cd = d['client_data']
        mv = d.get('model_version','v1')
        if mv not in models:
            return jsonify({'error':'bad version','request_id':rid}),400
        missing = [f for f in REQUIRED_FIELDS if f not in cd]
        if missing:
            return jsonify({'error':f'Missing: {missing}','request_id':rid}),400
        x = prepare_features(cd)
        m = models[mv]
        p = int(m.predict(x)[0])
        prob = float(m.predict_proba(x)[0][1])
        return jsonify({'prediction':p,'probability':round(prob,4),'risk_level':'high' if prob>0.5 else 'low','model_version':mv,'request_id':rid,'timestamp':datetime.now(timezone.utc).isoformat()})
    except Exception as e:
        logger.error(f'Error: {e}')
        return jsonify({'error':'internal','request_id':rid}),500

if __name__ == '__main__':
    app.run(host='0.0.0.0',port=int(os.environ.get('PORT',5000)),debug=False)