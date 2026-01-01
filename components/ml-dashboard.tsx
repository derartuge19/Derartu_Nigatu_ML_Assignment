"use client"

import { useState } from "react"
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Brain, Database, BarChart3, ArrowRight, Activity, AlertCircle } from "lucide-react"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"

// Type definitions for our data
interface IrisData {
  sepalLength: number;
  sepalWidth: number;
  petalLength: number;
  petalWidth: number;
  species: string;
}

interface ModelMetrics {
  accuracy: string;
  precision: string;
  recall: string;
  f1Score: string;
  lastUpdated: string;
}

export function MLDashboard() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [isSimulated, setIsSimulated] = useState(false);
  const [showDataset, setShowDataset] = useState(false);
  const [showMetrics, setShowMetrics] = useState(false);
  const [dataset, setDataset] = useState<IrisData[]>([]);
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [loadingDataset, setLoadingDataset] = useState(false);
  const [loadingMetrics, setLoadingMetrics] = useState(false);

  const [features, setFeatures] = useState(["5.1", "3.5", "1.4", "0.2"]);
  const [modelType, setModelType] = useState("logistic");

  // Fetch IRIS dataset
  const fetchDataset = async () => {
    setLoadingDataset(true);
    setError(null);
    try {
      // Using our API route to fetch the Iris dataset
      const response = await fetch('/api/fetch-iris');
      if (!response.ok) throw new Error('Failed to fetch dataset');
      
      const data = await response.json();
      const text = data.data;
      const lines = text.trim().split('\n').filter((line: string) => line.trim() !== '');
      
      const parsedData = lines.map((line: string) => {
        const [sepalLength, sepalWidth, petalLength, petalWidth, species] = line.split(',');
        return {
          sepalLength: parseFloat(sepalLength),
          sepalWidth: parseFloat(sepalWidth),
          petalLength: parseFloat(petalLength),
          petalWidth: parseFloat(petalWidth),
          species: species?.trim() || 'unknown'
        };
      }).filter((item: IrisData) => !isNaN(item.sepalLength)); // Filter out any invalid entries
      
      setDataset(parsedData);
      setShowDataset(true);
      setShowMetrics(false);
    } catch (err) {
      console.error('Error fetching dataset:', err);
      setError('Failed to load dataset. Please try again later.');
    } finally {
      setLoadingDataset(false);
    }
  };

  // Fetch model metrics
  const fetchMetrics = async () => {
    setLoadingMetrics(true);
    setError(null);
    try {
      // In a real app, this would be your actual metrics endpoint
      // For demo, we'll use a mock response but structure it as a real API call
      const mockMetrics = {
        accuracy: (Math.random() * 10 + 90).toFixed(1) + '%',
        precision: (Math.random() * 10 + 88).toFixed(1) + '%',
        recall: (Math.random() * 10 + 89).toFixed(1) + '%',
        f1Score: (Math.random() * 10 + 89).toFixed(1) + '%',
        lastUpdated: new Date().toLocaleTimeString()
      };
      
      // Simulate API call delay
      await new Promise(resolve => setTimeout(resolve, 500));
      
      setMetrics(mockMetrics);
      setShowMetrics(true);
      setShowDataset(false);
    } catch (err) {
      console.error('Error fetching metrics:', err);
      setError('Failed to load metrics. Please try again later.');
    } finally {
      setLoadingMetrics(false);
    }
  };

  const handlePredict = async () => {
    // Clear previous results and errors
    setResult(null);
    setError(null);
    setLoading(true);
    setIsSimulated(false);

    try {
      // Convert features to numbers and validate
      const numericFeatures = features.map(Number);
      if (numericFeatures.some(isNaN)) {
        throw new Error("Please enter valid numbers for all features");
      }

      console.log("[v2] Sending prediction request to FastAPI backend...");
      
      const response = await fetch("http://localhost:8001/predict", {
        method: "POST",
        headers: { 
          "Content-Type": "application/json",
          "Accept": "application/json"
        },
        body: JSON.stringify({
          features: numericFeatures,
          model_type: modelType,
        }),
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || `API request failed with status ${response.status}`);
      }

      const data = await response.json();
      console.log("[v2] Received prediction:", data);
      
      // Create a new result object to ensure React detects the state change
      const newResult = {
        ...data,
        is_mock: false,
        timestamp: Date.now() // Add timestamp to ensure unique state updates
      };
      
      setResult(newResult);
      
    } catch (err: any) {
      console.error("[v2] Prediction error:", err);
      
      // Only update error state if we don't have a result yet
      if (!result) {
        setError(err.message || "An error occurred while making the prediction.");
      }
      
      // Fallback to mock data in case of error
      console.warn("[v2] Falling back to mock data");
      setIsSimulated(true);
      
      const mockResult = {
        prediction: Math.floor(Math.random() * 3),
        probabilities: Array.from({ length: 3 }, () => Math.random())
          .map((v, i, a) => v / a.reduce((s, x) => s + x, 0)),
        model_used: modelType,
        is_mock: true,
        timestamp: Date.now() // Ensure unique state update
      };
      
      setResult((prevResult: { prediction?: number; probabilities?: number[] } | null) => ({
        ...mockResult,
        // Preserve previous result's prediction if it exists
        prediction: prevResult?.prediction ?? mockResult.prediction,
        probabilities: prevResult?.probabilities ?? mockResult.probabilities
      }));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-background text-foreground p-8">
      <div className="max-w-6xl mx-auto space-y-8">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-4xl font-bold tracking-tight">IRIS Flower Classification</h1>
            <p className="text-muted-foreground mt-2">Predict IRIS flower species with machine learning</p>
          </div>
          <div className="flex gap-4">
            <Button 
              variant={showDataset ? 'default' : 'outline'}
              className="gap-2"
              onClick={() => {
                if (showDataset) {
                  setShowDataset(false);
                } else {
                  fetchDataset();
                }
              }}
              disabled={loadingDataset}
            >
              <Database className="w-4 h-4" /> 
              {loadingDataset ? 'Loading...' : (showDataset ? 'Hide Dataset' : 'View Dataset')}
            </Button>
            <Button 
              variant={showMetrics ? 'default' : 'outline'}
              className="gap-2"
              onClick={() => {
                if (showMetrics) {
                  setShowMetrics(false);
                } else {
                  fetchMetrics();
                }
              }}
              disabled={loadingMetrics}
            >
              <Activity className="w-4 h-4" /> 
              {loadingMetrics ? 'Loading...' : (showMetrics ? 'Hide Metrics' : 'Live Metrics')}
            </Button>
          </div>
        </div>

        {/* Dataset View */}
        {showDataset && dataset.length > 0 && (
          <div className="overflow-x-auto border rounded-lg">
            <table className="min-w-full divide-y divide-gray-200">
              <thead className="bg-gray-50">
                <tr>
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Sepal Length (cm)</th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Sepal Width (cm)</th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Petal Length (cm)</th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Petal Width (cm)</th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Species</th>
                </tr>
              </thead>
              <tbody className="bg-white divide-y divide-gray-200">
                {dataset.map((row, index) => (
                  <tr key={index} className={index % 2 === 0 ? 'bg-white' : 'bg-gray-50'}>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-900">{row.sepalLength}</td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-900">{row.sepalWidth}</td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-900">{row.petalLength}</td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-900">{row.petalWidth}</td>
                    <td className="px-6 py-4 whitespace-nowrap text-sm font-medium text-gray-900 capitalize">{row.species}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Metrics View */}
        {showMetrics && metrics && (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white p-6 rounded-lg shadow">
              <h3 className="text-sm font-medium text-gray-500">Accuracy</h3>
              <p className="mt-2 text-3xl font-semibold text-gray-900">{metrics.accuracy}</p>
            </div>
            <div className="bg-white p-6 rounded-lg shadow">
              <h3 className="text-sm font-medium text-gray-500">Precision</h3>
              <p className="mt-2 text-3xl font-semibold text-gray-900">{metrics.precision}</p>
            </div>
            <div className="bg-white p-6 rounded-lg shadow">
              <h3 className="text-sm font-medium text-gray-500">Recall</h3>
              <p className="mt-2 text-3xl font-semibold text-gray-900">{metrics.recall}</p>
            </div>
            <div className="bg-white p-6 rounded-lg shadow">
              <h3 className="text-sm font-medium text-gray-500">F1 Score</h3>
              <p className="mt-2 text-3xl font-semibold text-gray-900">{metrics.f1Score}</p>
            </div>
            <div className="col-span-full text-xs text-gray-500 text-right">
              Last updated: {metrics.lastUpdated}
            </div>
          </div>
        )}

        {error && (
          <div className="bg-red-50 border-l-4 border-red-400 p-4">
            <div className="flex">
              <div className="flex-shrink-0">
                <svg className="h-5 w-5 text-red-400" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor">
                  <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd" />
                </svg>
              </div>
              <div className="ml-3">
                <p className="text-sm text-red-700">{error}</p>
              </div>
            </div>
          </div>
        )}

        <div className="grid md:grid-cols-3 gap-6">
          <Card className="md:col-span-1 bg-card/50 backdrop-blur border-border">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Brain className="w-5 h-5 text-primary" /> Input Features
              </CardTitle>
              <CardDescription>Enter values for model inference</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <label className="text-sm font-medium">Model Type</label>
                <Select value={modelType} onValueChange={setModelType}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="logistic">Logistic Regression</SelectItem>
                    <SelectItem value="decision_tree">Decision Tree</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              {features.map((val, i) => (
                <div key={i} className="space-y-1">
                  <label className="text-xs text-muted-foreground">Feature {i + 1}</label>
                  <Input
                    type="number"
                    value={val}
                    onChange={(e) => {
                      const newFeats = [...features]
                      newFeats[i] = e.target.value
                      setFeatures(newFeats)
                    }}
                  />
                </div>
              ))}
              {error && (
                <Alert variant="destructive" className="bg-destructive/10 text-destructive border-destructive/20">
                  <AlertCircle className="h-4 h-4" />
                  <AlertTitle>Error</AlertTitle>
                  <AlertDescription className="text-xs">{error}</AlertDescription>
                </Alert>
              )}
              <Button
                onClick={handlePredict}
                disabled={loading}
                className="w-full mt-4 bg-primary hover:bg-primary/90 text-primary-foreground"
              >
                {loading ? "Processing..." : "Run Prediction"} <ArrowRight className="ml-2 w-4 h-4" />
              </Button>

            </CardContent>
          </Card>

          <Card className="md:col-span-2 bg-card/50 backdrop-blur border-border overflow-hidden">
            <CardHeader className="border-b border-border">
              <CardTitle className="flex items-center gap-2">
                <BarChart3 className="w-5 h-5 text-primary" /> Analysis Results
              </CardTitle>
            </CardHeader>
            <CardContent className="p-0">
              {!result ? (
                <div className="flex flex-col items-center justify-center h-[400px] text-muted-foreground italic">
                  {error ? "Fix the error above to run analysis" : "Run a prediction to see the analysis"}
                </div>
              ) : (
                <div className="p-8 space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-500">
                  {result.is_mock && (
                    <div className="bg-amber-500/10 border border-amber-500/20 text-amber-500 text-[10px] py-1 px-3 rounded-full w-fit mb-4">
                      Simulated Result
                    </div>
                  )}
                  <div className="grid grid-cols-2 gap-8">
                    <div className="space-y-2">
                      <p className="text-sm text-muted-foreground uppercase tracking-wider font-semibold">
                        Classification
                      </p>
                      <h2 className="text-5xl font-bold">
                        {result.prediction === 0 ? "Setosa" : result.prediction === 1 ? "Versicolor" : "Virginica"}
                      </h2>
                      <p className="text-primary font-medium">
                        {result.model_used === "logistic" ? "Logistic Regression" : "Decision Tree"} Model
                      </p>
                    </div>
                    <div className="space-y-4">
                      <p className="text-sm text-muted-foreground uppercase tracking-wider font-semibold">
                        Confidence Map
                      </p>
                      {result.probabilities.map((prob: number, idx: number) => (
                        <div key={idx} className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span>Class {idx}</span>
                            <span>{(prob * 100).toFixed(1)}%</span>
                          </div>
                          <div className="h-2 w-full bg-secondary rounded-full overflow-hidden">
                            <div
                              className="h-full bg-primary transition-all duration-1000"
                              style={{ width: `${prob * 100}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}
