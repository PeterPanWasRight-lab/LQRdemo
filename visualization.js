/**
 * Discrete LQR Visualization
 * JavaScript implementation of MATLAB code for 3D value function surfaces
 */

// System parameters (same as MATLAB)
const A = 0.8;
const B = 1;
const Q = 1;
const R = 1;
const x0 = 5;
const N = 10;

// Update parameter display
document.getElementById('param-A').textContent = A;
document.getElementById('param-B').textContent = B;
document.getElementById('param-Q').textContent = Q;
document.getElementById('param-R').textContent = R;
document.getElementById('param-x0').textContent = x0;
document.getElementById('param-N').textContent = N;

/**
 * Compute discrete LQR solution using Riccati backward recursion
 * Returns {P, K_opt, x_opt, u_opt}
 */
function computeLQR() {
    // Initialize arrays
    const P = new Array(N + 1).fill(0);
    const K_opt = new Array(N).fill(0);
    
    // Terminal condition
    P[N] = Q;
    
    // Backward Riccati recursion
    for (let k = N - 1; k >= 0; k--) {
        K_opt[k] = (R + B * P[k + 1] * B) ** (-1) * (B * P[k + 1] * A);
        P[k] = Q + A * P[k + 1] * A - A * P[k + 1] * B * K_opt[k];
    }
    
    // Forward simulation for optimal trajectory
    const x_opt = new Array(N + 1).fill(0);
    const u_opt = new Array(N).fill(0);
    x_opt[0] = x0;
    
    for (let k = 0; k < N; k++) {
        u_opt[k] = -K_opt[k] * x_opt[k];
        if (k < N - 1) {
            x_opt[k + 1] = A * x_opt[k] + B * u_opt[k];
        }
    }
    
    return { P, K_opt, x_opt, u_opt };
}

/**
 * Generate meshgrid data for state value function surface
 * Returns {x_range, k_range, X, K, V_x}
 */
function generateStateSurfaceData(P) {
    const x_range = linspace(-10, 10, 50);
    const k_range = Array.from({length: N}, (_, i) => i + 1); // 1 to N
    
    // Create meshgrid
    const X = [];
    const K = [];
    const V_x = [];
    
    for (let i = 0; i < k_range.length; i++) {
        const k = k_range[i];
        const rowX = [];
        const rowK = [];
        const rowV = [];
        
        for (let j = 0; j < x_range.length; j++) {
            const x = x_range[j];
            rowX.push(x);
            rowK.push(k);
            // V_k(x) = P[k-1] * x^2  (since P index starts at 0 for k=1)
            rowV.push(P[k - 1] * x * x);
        }
        
        X.push(rowX);
        K.push(rowK);
        V_x.push(rowV);
    }
    
    return { x_range, k_range, X, K, V_x };
}

/**
 * Generate meshgrid data for control value function surface
 * Returns {u_range, K_u_vals, U, K_u, V_u, Q_vals}
 */
function generateControlSurfaceData(P, x_opt, u_opt) {
    const u_range = linspace(-8, 8, 50);
    const K_u_vals = Array.from({length: N - 1}, (_, i) => i + 1); // 1 to N-1
    
    // Create meshgrid
    const U = [];
    const K_u = [];
    const V_u = [];
    
    // Also compute Q values along optimal trajectory
    const Q_vals = new Array(N - 1).fill(0);
    
    for (let i = 0; i < K_u_vals.length; i++) {
        const k = K_u_vals[i];
        const k_idx = k - 1; // zero-based index
        const x_k = x_opt[k_idx];
        
        const rowU = [];
        const rowK = [];
        const rowV = [];
        
        for (let j = 0; j < u_range.length; j++) {
            const u = u_range[j];
            rowU.push(u);
            rowK.push(k);
            
            // Q_k(x_k, u) = x_k^T Q x_k + u^T R u + V_{k+1}(x_{k+1})
            const x_next = A * x_k + B * u;
            const value = x_k * Q * x_k + u * R * u + P[k] * x_next * x_next;
            rowV.push(value);
        }
        
        U.push(rowU);
        K_u.push(rowK);
        V_u.push(rowV);
        
        // Optimal Q value
        const u_k = u_opt[k_idx];
        Q_vals[k_idx] = x_k * Q * x_k + u_k * R * u_k + P[k] * (A * x_k + B * u_k) ** 2;
    }
    
    return { u_range, K_u_vals, U, K_u, V_u, Q_vals };
}

/**
 * Generate trajectory data for 2D plots
 */
function generateTrajectoryData(x_opt, u_opt) {
    const stateTrajectory = {
        k: Array.from({length: N + 1}, (_, i) => i), // 0 to N
        x: x_opt,
        markers: x_opt.map((x, i) => ({k: i, x: x}))
    };
    
    const controlTrajectory = {
        k: Array.from({length: N}, (_, i) => i), // 0 to N-1
        u: u_opt,
        markers: u_opt.map((u, i) => ({k: i, u: u}))
    };
    
    return { stateTrajectory, controlTrajectory };
}

/**
 * Utility function to create linearly spaced array
 */
function linspace(start, stop, num) {
    const step = (stop - start) / (num - 1);
    return Array.from({length: num}, (_, i) => start + i * step);
}

/**
 * Format number for display
 */
function formatNumber(num, precision = 4) {
    return num.toFixed(precision);
}

/**
 * Update results display with computed data
 */
function updateResultsDisplay(lqrData, P, K_opt, x_opt, u_opt, Q_vals) {
    // Riccati results
    const riccatiHtml = `
        <p><strong>P₀ (initial):</strong> ${formatNumber(P[0])}</p>
        <p><strong>P_N (terminal):</strong> ${formatNumber(P[N])}</p>
        <p><strong>Steady-state P:</strong> ${formatNumber(P[0])}</p>
        <p><strong>Convergence:</strong> ${Math.abs(P[0] - P[1]) < 1e-4 ? '✓ Converged' : 'Not fully converged'}</p>
        <p><strong>Riccati equation:</strong> Pₖ = Q + AᵀPₖ₊₁A - AᵀPₖ₊₁B(R + BᵀPₖ₊₁B)⁻¹BᵀPₖ₊₁A</p>
    `;
    document.getElementById('riccati-results').innerHTML = riccatiHtml;
    
    // Gain results
    let gainHtml = `<p><strong>K₀ (initial gain):</strong> ${formatNumber(K_opt[0])}</p>`;
    gainHtml += `<p><strong>K_N₋₁ (final gain):</strong> ${formatNumber(K_opt[N-1])}</p>`;
    gainHtml += `<p><strong>Optimal control law:</strong> uₖ = -Kₖxₖ</p>`;
    gainHtml += `<div style="margin-top: 10px;"><strong>All gains:</strong><br>`;
    for (let k = 0; k < Math.min(5, K_opt.length); k++) {
        gainHtml += `K[${k}] = ${formatNumber(K_opt[k])}<br>`;
    }
    if (K_opt.length > 5) gainHtml += `... (${K_opt.length - 5} more)`;
    gainHtml += `</div>`;
    document.getElementById('gain-results').innerHTML = gainHtml;
    
    // Performance results
    let J_total = 0;
    for (let k = 0; k < N; k++) {
        J_total += x_opt[k] ** 2 * Q;
        if (k < N - 1) {
            J_total += u_opt[k] ** 2 * R;
        }
    }
    J_total += x_opt[N] ** 2 * Q;
    
    const performanceHtml = `
        <p><strong>Total cost J:</strong> ${formatNumber(J_total)}</p>
        <p><strong>Final state x_N:</strong> ${formatNumber(x_opt[N])}</p>
        <p><strong>Optimality error:</strong> ${formatNumber(0, 6)} (theoretical)</p>
        <p><strong>Cost components:</strong></p>
        <ul style="margin-left: 20px;">
            <li>State cost: ${formatNumber(x_opt.reduce((sum, x) => sum + x*x*Q, 0))}</li>
            <li>Control cost: ${formatNumber(u_opt.reduce((sum, u) => sum + u*u*R, 0))}</li>
        </ul>
    `;
    document.getElementById('performance-results').innerHTML = performanceHtml;
}

/**
 * Create state value function surface plot
 */
function createStateSurfacePlot(X, K, V_x, x_opt, P) {
    const k_range = Array.from({length: N}, (_, i) => i + 1);
    const valleyLine = {
        x: new Array(k_range.length).fill(0),
        y: k_range,
        z: new Array(k_range.length).fill(0),
        type: 'scatter3d',
        mode: 'lines',
        name: 'Valley line (x=0)',
        line: { color: 'red', width: 6 },
        showlegend: true
    };
    
    // Optimal trajectory points
    const optimalPoints = {
        x: x_opt.slice(0, N-1),
        y: k_range.slice(0, N-1),
        z: k_range.slice(0, N-1).map((k, i) => P[k-1] * x_opt[i] ** 2),
        type: 'scatter3d',
        mode: 'markers',
        name: 'Optimal trajectory',
        marker: { 
            color: 'yellow', 
            size: 8, 
            symbol: 'circle',
            line: { color: 'black', width: 1 }
        },
        showlegend: true
    };
    
    // Optimal trajectory line
    const optimalLine = {
        x: x_opt.slice(0, N-1),
        y: k_range.slice(0, N-1),
        z: k_range.slice(0, N-1).map((k, i) => P[k-1] * x_opt[i] ** 2),
        type: 'scatter3d',
        mode: 'lines',
        name: 'Optimal path',
        line: { color: 'red', width: 3, dash: 'dash' },
        showlegend: true
    };
    
    // Surface trace
    const surfaceTrace = {
        x: X,
        y: K,
        z: V_x,
        type: 'surface',
        name: 'V_k(x)',
        colorscale: 'Jet',
        opacity: 0.8,
        showscale: true,
        colorbar: { title: 'V_k(x)', len: 0.75 }
    };
    
    const layout = {
        title: 'State Value Function Vₖ(x) = xᵀPₖx',
        scene: {
            xaxis: { title: 'State x', gridcolor: 'lightgray', backgroundcolor: 'white' },
            yaxis: { title: 'Time step k', gridcolor: 'lightgray', backgroundcolor: 'white' },
            zaxis: { title: 'Value function Vₖ(x)', gridcolor: 'lightgray', backgroundcolor: 'white' },
            camera: { eye: { x: 1.5, y: 1.5, z: 1.2 } },
            aspectratio: { x: 1, y: 1, z: 0.8 }
        },
        margin: { l: 0, r: 0, b: 0, t: 40 },
        showlegend: true,
        legend: { x: 0.8, y: 0.9 }
    };
    
    const data = [surfaceTrace, valleyLine, optimalPoints, optimalLine];
    Plotly.newPlot('state-chart', data, layout, { responsive: true });
}

/**
 * Create control value function surface plot
 */
function createControlSurfacePlot(U, K_u, V_u, u_opt, Q_vals) {
    // Optimal control points
    const optimalControlPoints = {
        x: u_opt.slice(0, N-1),
        y: Array.from({length: N-1}, (_, i) => i + 1),
        z: Q_vals,
        type: 'scatter3d',
        mode: 'markers',
        name: 'Optimal control',
        marker: { 
            color: 'yellow', 
            size: 8, 
            symbol: 'circle',
            line: { color: 'black', width: 1 }
        },
        showlegend: true
    };
    
    // Optimal control line
    const optimalControlLine = {
        x: u_opt.slice(0, N-1),
        y: Array.from({length: N-1}, (_, i) => i + 1),
        z: Q_vals,
        type: 'scatter3d',
        mode: 'lines',
        name: 'Optimal control path',
        line: { color: 'red', width: 3, dash: 'dash' },
        showlegend: true
    };
    
    // Vertical lines from u-axis to surface at optimal points
    const verticalLines = [];
    for (let k = 0; k < N-1; k++) {
        verticalLines.push({
            x: [u_opt[k], u_opt[k]],
            y: [k + 1, k + 1],
            z: [0, Q_vals[k]],
            type: 'scatter3d',
            mode: 'lines',
            name: k === 0 ? 'Minima lines' : '',
            line: { color: 'green', width: 2, dash: 'dot' },
            showlegend: k === 0
        });
    }
    
    // Surface trace
    const surfaceTrace = {
        x: U,
        y: K_u,
        z: V_u,
        type: 'surface',
        name: 'Q_k(x_k, u)',
        colorscale: 'Jet',
        opacity: 0.8,
        showscale: true,
        colorbar: { title: 'Q_k(x_k, u)', len: 0.75 }
    };
    
    const layout = {
        title: 'Action-Value Function Qₖ(xₖ, u) = xₖᵀQxₖ + uᵀRu + Vₖ₊₁(xₖ₊₁)',
        scene: {
            xaxis: { title: 'Control input u', gridcolor: 'lightgray', backgroundcolor: 'white' },
            yaxis: { title: 'Time step k', gridcolor: 'lightgray', backgroundcolor: 'white' },
            zaxis: { title: 'Q function Qₖ(xₖ, u)', gridcolor: 'lightgray', backgroundcolor: 'white' },
            camera: { eye: { x: 1.5, y: 1.5, z: 1.2 } },
            aspectratio: { x: 1, y: 1, z: 0.8 }
        },
        margin: { l: 0, r: 0, b: 0, t: 40 },
        showlegend: true,
        legend: { x: 0.8, y: 0.9 }
    };
    
    const data = [surfaceTrace, optimalControlPoints, optimalControlLine, ...verticalLines];
    Plotly.newPlot('control-chart', data, layout, { responsive: true });
}

/**
 * Create 2D state trajectory plot
 */
function createStateTrajectoryPlot(stateTrajectory) {
    const trace = {
        x: stateTrajectory.k,
        y: stateTrajectory.x,
        mode: 'lines+markers',
        name: 'State trajectory',
        line: { color: '#3498db', width: 3 },
        marker: { 
            color: '#e74c3c', 
            size: 8, 
            symbol: 'circle',
            line: { color: 'white', width: 1 }
        }
    };
    
    const layout = {
        title: 'Optimal State Trajectory xₖ',
        xaxis: { 
            title: 'Time step k', 
            gridcolor: 'lightgray',
            tickmode: 'linear',
            tick0: 0,
            dtick: 1
        },
        yaxis: { 
            title: 'State xₖ', 
            gridcolor: 'lightgray'
        },
        margin: { l: 60, r: 30, b: 60, t: 60 },
        showlegend: true,
        legend: { x: 0.8, y: 0.9 }
    };
    
    Plotly.newPlot('state-trajectory-chart', [trace], layout, { responsive: true });
}

/**
 * Create 2D control trajectory plot
 */
function createControlTrajectoryPlot(controlTrajectory) {
    const trace = {
        x: controlTrajectory.k,
        y: controlTrajectory.u,
        mode: 'lines+markers',
        name: 'Control sequence',
        line: { color: '#2ecc71', width: 3 },
        marker: { 
            color: '#e74c3c', 
            size: 8, 
            symbol: 'circle',
            line: { color: 'white', width: 1 }
        }
    };
    
    const layout = {
        title: 'Optimal Control Sequence uₖ',
        xaxis: { 
            title: 'Time step k', 
            gridcolor: 'lightgray',
            tickmode: 'linear',
            tick0: 0,
            dtick: 1
        },
        yaxis: { 
            title: 'Control input uₖ', 
            gridcolor: 'lightgray'
        },
        margin: { l: 60, r: 30, b: 60, t: 60 },
        showlegend: true,
        legend: { x: 0.8, y: 0.9 }
    };
    
    Plotly.newPlot('control-trajectory-chart', [trace], layout, { responsive: true });
}

/**
 * Main initialization function
 */
function initVisualization() {
    console.log('Initializing LQR visualization...');
    
    // Compute LQR solution
    const { P, K_opt, x_opt, u_opt } = computeLQR();
    
    // Generate surface data
    const stateData = generateStateSurfaceData(P);
    const controlData = generateControlSurfaceData(P, x_opt, u_opt);
    const trajectoryData = generateTrajectoryData(x_opt, u_opt);
    
    // Update results display
    updateResultsDisplay(null, P, K_opt, x_opt, u_opt, controlData.Q_vals);
    
    // Create plots
    createStateSurfacePlot(stateData.X, stateData.K, stateData.V_x, x_opt, P);
    createControlSurfacePlot(controlData.U, controlData.K_u, controlData.V_u, u_opt, controlData.Q_vals);
    createStateTrajectoryPlot(trajectoryData.stateTrajectory);
    createControlTrajectoryPlot(trajectoryData.controlTrajectory);
    
    console.log('Visualization complete!');
}

// Initialize when page loads
document.addEventListener('DOMContentLoaded', initVisualization);