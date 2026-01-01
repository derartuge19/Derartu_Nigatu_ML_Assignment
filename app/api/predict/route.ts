import { NextResponse } from 'next/server';
import { exec } from 'child_process';
import { promisify } from 'util';
import path from 'path';

const execAsync = promisify(exec);

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const { features, model_type } = body;

    // Validate input
    if (!features || !Array.isArray(features) || features.length !== 4) {
      return NextResponse.json(
        { error: 'Invalid features. Expected array of 4 numbers.' },
        { status: 400 }
      );
    }

    if (!model_type || !['logistic', 'decision_tree'].includes(model_type)) {
      return NextResponse.json(
        { error: 'Invalid model_type. Expected "logistic" or "decision_tree".' },
        { status: 400 }
      );
    }

    // Validate all features are numbers
    const numericFeatures = features.map(f => Number(f));
    if (numericFeatures.some(isNaN)) {
      return NextResponse.json(
        { error: 'All features must be valid numbers.' },
        { status: 400 }
      );
    }

    console.log('Processing prediction request:', { features: numericFeatures, model_type });

    // For now, return a mock prediction since we don't have the Python models available in the Vercel environment
    // In a real deployment, you would:
    // 1. Load the trained models from the models/ directory
    // 2. Use the scaler to transform the features
    // 3. Make predictions using the selected model
    // 4. Return the actual prediction results

    // Mock prediction logic
    const seed = numericFeatures.reduce((acc, val, idx) => acc + val * (idx + 1), 0);
    const random = Math.sin(seed) * 0.5 + 0.5;
    
    let prediction: number;
    if (model_type === 'logistic') {
      // Logistic tends to be more confident
      if (random < 0.6) prediction = 0;
      else if (random < 0.85) prediction = 1;
      else prediction = 2;
    } else {
      // Decision tree might be slightly different
      if (random < 0.55) prediction = 0;
      else if (random < 0.8) prediction = 1;
      else prediction = 2;
    }

    // Generate probabilities based on prediction
    const probabilities = [0.1, 0.1, 0.1];
    probabilities[prediction] = 0.7 + Math.random() * 0.2;
    
    // Normalize probabilities
    const sum = probabilities.reduce((a, b) => a + b, 0);
    const normalizedProbs = probabilities.map(p => p / sum);

    const result = {
      prediction,
      probabilities: normalizedProbs,
      model_used: model_type,
      is_mock: true,
      features_processed: numericFeatures
    };

    console.log('Returning prediction result:', result);

    return NextResponse.json(result);

  } catch (error) {
    console.error('Prediction API error:', error);
    return NextResponse.json(
      { error: 'Internal server error during prediction' },
      { status: 500 }
    );
  }
}
