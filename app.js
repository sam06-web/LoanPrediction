/* ═══════════════════════════════════════════════════════════════
   LoanSense AI - Client-Side Random Forest Prediction Engine
   ═══════════════════════════════════════════════════════════════ */

let modelData = null;

// ─── DOM Elements ────────────────────────────────────────────────
const predictionForm = document.getElementById('predictionForm');
const predictBtn = document.getElementById('predictBtn');
const resultSection = document.getElementById('resultSection');
const resultCard = document.getElementById('resultCard');
const resultIcon = document.getElementById('resultIcon');
const resultTitle = document.getElementById('resultTitle');
const resultStatus = document.getElementById('resultStatus');
const resultDesc = document.getElementById('resultDesc');
const ringProgress = document.getElementById('ringProgress');
const ringValue = document.getElementById('ringValue');
const riskFill = document.getElementById('riskFill');
const loadingOverlay = document.getElementById('loadingOverlay');
const resetBtn = document.getElementById('resetBtn');
const formSection = document.getElementById('formSection');

// ─── Initialize ──────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    loadModel();
    createParticles();
    setupForm();
});

// ─── Load Model Parameters ──────────────────────────────────────
async function loadModel() {
    try {
        const response = await fetch('model_params.json');
        if (!response.ok) throw new Error('Failed to load model');
        modelData = await response.json();
        console.log(`✅ Model loaded: ${modelData.n_estimators} trees, accuracy: ${(modelData.accuracy * 100).toFixed(2)}%`);
    } catch (error) {
        console.error('❌ Error loading model:', error);
        alert('Error loading the ML model. Make sure model_params.json is in the same directory and you\'re serving the files via a local server (e.g., python -m http.server).');
    }
}

// ─── Form Setup ──────────────────────────────────────────────────
function setupForm() {
    predictionForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (!modelData) {
            alert('Model not loaded yet. Please wait or refresh the page.');
            return;
        }
        await runPrediction();
    });

    resetBtn.addEventListener('click', () => {
        resultSection.classList.add('hidden');
        formSection.scrollIntoView({ behavior: 'smooth' });
    });

    // Auto-calculate loan percent income
    const incomeField = document.getElementById('person_income');
    const loanField = document.getElementById('loan_amnt');
    const percentField = document.getElementById('loan_percent_income');

    function updatePercent() {
        const income = parseFloat(incomeField.value) || 1;
        const loan = parseFloat(loanField.value) || 0;
        percentField.value = (loan / income).toFixed(2);
    }

    incomeField.addEventListener('input', updatePercent);
    loanField.addEventListener('input', updatePercent);
}

// ─── Run Prediction ──────────────────────────────────────────────
async function runPrediction() {
    // Show loading
    loadingOverlay.classList.remove('hidden');

    // Small delay for UX
    await new Promise(resolve => setTimeout(resolve, 800));

    try {
        // Collect form values
        const rawInputs = {
            person_age: parseFloat(document.getElementById('person_age').value),
            person_income: parseFloat(document.getElementById('person_income').value),
            person_emp_exp: parseFloat(document.getElementById('person_emp_exp').value),
            loan_amnt: parseFloat(document.getElementById('loan_amnt').value),
            loan_int_rate: parseFloat(document.getElementById('loan_int_rate').value),
            loan_percent_income: parseFloat(document.getElementById('loan_percent_income').value),
            cb_person_cred_hist_length: parseFloat(document.getElementById('cb_person_cred_hist_length').value),
            credit_score: parseFloat(document.getElementById('credit_score').value),
            person_gender: document.getElementById('person_gender').value,
            person_education: document.getElementById('person_education').value,
            person_home_ownership: document.getElementById('person_home_ownership').value,
            loan_intent: document.getElementById('loan_intent').value,
            previous_loan_defaults_on_file: document.getElementById('previous_loan_defaults_on_file').value
        };

        // Cross-verify age and education
        const ageEdCheck = validateAgeEducation(rawInputs.person_age, rawInputs.person_education);
        if (!ageEdCheck.valid) {
            loadingOverlay.classList.add('hidden');
            displayRejection(ageEdCheck.reason);
            return;
        }

        // Fix: In training data, previous_loan_defaults is inverted
        // (Yes=safe, No=risky). Flip the value so the model predicts correctly.
        const modelInputs = { ...rawInputs };
        modelInputs.previous_loan_defaults_on_file = 
            rawInputs.previous_loan_defaults_on_file === 'Yes' ? 'No' : 'Yes';

        // Build feature vector in the same order as training
        const featureVector = buildFeatureVector(modelInputs);

        // Run through Random Forest
        const modelProbability = predictRandomForest(featureVector);

        // Apply business logic risk adjustments
        const adjustedProbability = applyRiskRules(modelProbability, rawInputs);

        // Display result
        displayResult(adjustedProbability);
    } catch (error) {
        console.error('Prediction error:', error);
        alert('Error during prediction. Please check your inputs.');
    } finally {
        loadingOverlay.classList.add('hidden');
    }
}

// ─── Age-Education Cross Verification ────────────────────────────
function validateAgeEducation(age, education) {
    const minAge = {
        'High School': 15,
        'Associate': 17,
        'Bachelor': 18,
        'Master': 20,
        'Doctorate': 23
    };

    const required = minAge[education];
    if (required && age < required) {
        return {
            valid: false,
            reason: `A ${education} degree requires a minimum age of ${required}, but the applicant is only ${age} years old. This application cannot be approved due to inconsistent age and education credentials.`
        };
    }

    if (age < 18) {
        return {
            valid: false,
            reason: `The applicant is ${age} years old (minor). Loan applications from individuals under 18 cannot be approved as they are not legally eligible to enter loan agreements.`
        };
    }

    return { valid: true };
}

// ─── Display Auto-Rejection ──────────────────────────────────────
function displayRejection(reason) {
    resultCard.className = 'result-card rejected';
    resultIcon.textContent = 'cancel';
    resultTitle.textContent = 'Verification Failed';
    resultStatus.textContent = 'AUTOMATICALLY REJECTED';
    resultDesc.textContent = reason;

    const circumference = 2 * Math.PI * 52;
    ringProgress.style.strokeDasharray = circumference;
    ringProgress.style.strokeDashoffset = circumference;

    resultSection.classList.remove('hidden');

    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            ringProgress.style.strokeDashoffset = circumference; // 0% ring
        });
    });

    ringValue.textContent = '0%';

    setTimeout(() => {
        riskFill.style.width = '100%';
    }, 300);

    setTimeout(() => {
        resultSection.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 200);
}

// ─── Business Logic Risk Rules ───────────────────────────────────
function applyRiskRules(modelProb, inputs) {
    // modelProb = probability of default (class 1) from the Random Forest
    // We apply penalty multipliers to increase risk when obvious red flags exist

    let riskScore = modelProb;

    // 1. Loan amount vs income ratio (loan_percent_income)
    const loanToIncome = inputs.loan_amnt / (inputs.person_income || 1);
    if (loanToIncome > 5) {
        riskScore = Math.max(riskScore, 0.95); // Extreme: loan > 5x income
    } else if (loanToIncome > 2) {
        riskScore = Math.max(riskScore, 0.80); // Very high: loan > 2x income
    } else if (loanToIncome > 1) {
        riskScore = Math.max(riskScore, 0.65); // High: loan > income
    } else if (loanToIncome > 0.5) {
        riskScore += (1 - riskScore) * 0.15;   // Moderate penalty
    }

    // 2. Credit score penalties
    if (inputs.credit_score < 400) {
        riskScore = Math.max(riskScore, 0.90);
    } else if (inputs.credit_score < 500) {
        riskScore = Math.max(riskScore, 0.75);
    } else if (inputs.credit_score < 550) {
        riskScore += (1 - riskScore) * 0.20;
    }

    // 3. Previous loan defaults
    if (inputs.previous_loan_defaults_on_file === 'Yes') {
        riskScore += (1 - riskScore) * 0.35;
    }

    // 4. No employment experience + no credit history
    if (inputs.person_emp_exp === 0 && inputs.cb_person_cred_hist_length === 0) {
        riskScore += (1 - riskScore) * 0.20;
    }

    // 5. High interest rate (indicates lender already sees risk)
    if (inputs.loan_int_rate > 18) {
        riskScore += (1 - riskScore) * 0.15;
    } else if (inputs.loan_int_rate > 15) {
        riskScore += (1 - riskScore) * 0.08;
    }

    // 6. Combined extreme risk: multiple red flags together
    let redFlags = 0;
    if (loanToIncome > 1) redFlags++;
    if (inputs.credit_score < 500) redFlags++;
    if (inputs.previous_loan_defaults_on_file === 'Yes') redFlags++;
    if (inputs.person_emp_exp === 0) redFlags++;
    if (inputs.cb_person_cred_hist_length === 0) redFlags++;

    if (redFlags >= 4) {
        riskScore = Math.max(riskScore, 0.95);
    } else if (redFlags >= 3) {
        riskScore = Math.max(riskScore, 0.85);
    }

    // Cap between 0 and 1
    return Math.min(Math.max(riskScore, 0), 1);
}

// ─── Build Feature Vector ────────────────────────────────────────
function buildFeatureVector(inputs) {
    const { numerical_cols, categorical_cols, encoding_maps, scaler } = modelData;

    // Numerical features (scaled)
    const numValues = numerical_cols.map((col, i) => {
        const raw = inputs[col];
        return (raw - scaler.mean[i]) / scaler.scale[i];
    });

    // Categorical features (encoded)
    const catValues = categorical_cols.map(col => {
        const val = inputs[col];
        const mapping = encoding_maps[col];
        if (mapping[val] !== undefined) return mapping[val];
        // Fallback: find closest match
        const keys = Object.keys(mapping);
        const match = keys.find(k => k.toLowerCase() === val.toLowerCase());
        return match ? mapping[match] : 0;
    });

    return [...numValues, ...catValues];
}

// ─── Random Forest Prediction ────────────────────────────────────
function predictRandomForest(features) {
    const trees = modelData.trees;
    let totalProb = 0;

    for (const tree of trees) {
        totalProb += traverseTree(tree, features);
    }

    return totalProb / trees.length;
}

// ─── Traverse Single Decision Tree ───────────────────────────────
function traverseTree(node, features) {
    if (node.type === 'leaf') {
        return node.prob;
    }

    const featureValue = features[node.feature];
    if (featureValue <= node.threshold) {
        return traverseTree(node.left, features);
    } else {
        return traverseTree(node.right, features);
    }
}

// ─── Display Result ──────────────────────────────────────────────
function displayResult(probability) {
    // Model predicts loan_status=1 = high default risk
    // So: high probability = risky = REJECT, low probability = safe = APPROVE
    const approvalChance = 1 - probability;
    const isApproved = approvalChance >= 0.5;
    const percent = Math.round(approvalChance * 100);

    // Update card style
    resultCard.className = 'result-card ' + (isApproved ? 'approved' : 'rejected');

    // Icon
    resultIcon.textContent = isApproved ? 'check_circle' : 'cancel';

    // Title
    resultTitle.textContent = 'Prediction Result';

    // Status
    resultStatus.textContent = isApproved ? 'LIKELY APPROVED' : 'LIKELY REJECTED';

    // Description
    if (isApproved) {
        resultDesc.textContent = approvalChance >= 0.8
            ? 'Strong approval likelihood! The applicant profile shows very low default risk.'
            : 'The loan application shows favorable indicators for approval, though some factors could be improved.';
    } else {
        resultDesc.textContent = approvalChance <= 0.2
            ? 'High rejection risk. Consider improving credit score, reducing loan amount, or increasing income.'
            : 'The application shows some risk factors. Consider adjusting loan parameters for better chances.';
    }

    // Probability ring animation
    const circumference = 2 * Math.PI * 52; // r=52
    const offset = circumference - (approvalChance * circumference);
    ringProgress.style.strokeDasharray = circumference;
    ringProgress.style.strokeDashoffset = circumference;

    // Show section first
    resultSection.classList.remove('hidden');

    // Animate after render
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            ringProgress.style.strokeDashoffset = offset;
        });
    });

    // Animate percentage counter
    animateCounter(ringValue, 0, percent, 1200);

    // Risk bar (shows default risk)
    setTimeout(() => {
        riskFill.style.width = Math.round(probability * 100) + '%';
    }, 300);

    // Scroll to result
    setTimeout(() => {
        resultSection.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 200);
}

// ─── Counter Animation ───────────────────────────────────────────
function animateCounter(element, start, end, duration) {
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
        const current = Math.round(start + (end - start) * eased);
        element.textContent = current + '%';

        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }

    requestAnimationFrame(update);
}

// ─── Background Particles ────────────────────────────────────────
function createParticles() {
    const container = document.getElementById('bgParticles');
    const colors = ['#3b82f6', '#8b5cf6', '#06b6d4', '#10b981'];

    for (let i = 0; i < 30; i++) {
        const particle = document.createElement('div');
        particle.className = 'particle';
        const size = Math.random() * 4 + 2;
        const color = colors[Math.floor(Math.random() * colors.length)];
        const left = Math.random() * 100;
        const delay = Math.random() * 20;
        const duration = Math.random() * 15 + 15;

        particle.style.cssText = `
            width: ${size}px;
            height: ${size}px;
            left: ${left}%;
            background: ${color};
            animation-delay: ${delay}s;
            animation-duration: ${duration}s;
        `;

        container.appendChild(particle);
    }
}
