import React, { useState, useCallback } from 'react';
import axios from 'axios';
import { UploadCloud, FileText, CheckCircle2, Loader2, Download } from 'lucide-react';

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleDragOver = useCallback((e) => {
    e.preventDefault();
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      setImage(file);
      setPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  }, []);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file && file.type.startsWith('image/')) {
      setImage(file);
      setPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleAnalyze = async () => {
    if (!image) return;
    
    setLoading(true);
    setError(null);
    const formData = new FormData();
    formData.append('file', image);

    try {
      const response = await axios.post('http://127.0.0.1:8000/api/analyze', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      setResult(response.data);
    } catch (err) {
      setError(err.response?.data?.detail || "An error occurred during analysis.");
    } finally {
      setLoading(false);
    }
  };

  const handleDownload = () => {
    if (result?.report_id) {
      window.open(`http://127.0.0.1:8000/api/download/${result.report_id}`, '_blank');
    }
  };

  return (
    <div className="min-h-screen bg-slate-900 text-slate-100 flex flex-col font-sans">
      {/* Header */}
      <header className="bg-slate-800 border-b border-slate-700 py-6 px-8 shadow-lg">
        <div className="max-w-6xl mx-auto flex items-center gap-3">
          <div className="bg-blue-500 p-2 rounded-lg">
            <svg className="w-8 h-8 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M19.428 15.428a2 2 0 00-1.022-.547l-2.387-.477a6 6 0 00-3.86.517l-.318.158a6 6 0 01-3.86.517L6.05 15.21a2 2 0 00-1.806.547M8 4h8l-1 1v5.172a2 2 0 00.586 1.414l5 5c1.26 1.26.367 3.414-1.415 3.414H4.828c-1.782 0-2.674-2.154-1.414-3.414l5-5A2 2 0 009 10.172V5L8 4z" />
            </svg>
          </div>
          <div>
            <h1 className="text-2xl font-bold bg-gradient-to-r from-blue-400 to-cyan-300 bg-clip-text text-transparent">Nexus AI X-Ray</h1>
            <p className="text-sm text-slate-400">Deep Learning Diagnostic System</p>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-6xl mx-auto w-full p-8 grid md:grid-cols-2 gap-8">
        
        {/* Left Column: Input */}
        <div className="space-y-6">
          <div className="bg-slate-800/50 border border-slate-700 rounded-2xl p-6 backdrop-blur-sm">
            <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
              <UploadCloud className="text-blue-400" />
              Upload Radiograph
            </h2>
            
            <div 
              onDragOver={handleDragOver}
              onDrop={handleDrop}
              className={`border-2 border-dashed rounded-xl p-8 text-center transition-all cursor-pointer ${
                preview ? 'border-blue-500/50 bg-blue-500/5' : 'border-slate-600 hover:border-blue-500 hover:bg-slate-800'
              }`}
            >
              <input 
                type="file" 
                id="file-upload"
                className="hidden" 
                accept="image/*"
                onChange={handleFileChange}
              />
              
              {!preview ? (
                <label htmlFor="file-upload" className="cursor-pointer flex flex-col items-center gap-3">
                  <div className="bg-slate-700 p-4 rounded-full text-slate-300 mb-2">
                    <UploadCloud size={32} />
                  </div>
                  <p className="text-lg font-medium">Drag & drop your X-Ray here</p>
                  <p className="text-slate-400 text-sm">or click to browse from device</p>
                  <p className="text-slate-500 text-xs mt-2">Supports JPG, PNG, DICOM (converted)</p>
                </label>
              ) : (
                <div className="relative group">
                  <img src={preview} alt="Preview" className="max-h-80 mx-auto rounded-lg shadow-lg border border-slate-600" />
                  <label htmlFor="file-upload" className="absolute inset-0 bg-black/60 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center rounded-lg cursor-pointer text-white font-medium">
                    Change Image
                  </label>
                </div>
              )}
            </div>

            <button
              onClick={handleAnalyze}
              disabled={!image || loading}
              className={`w-full mt-6 py-4 rounded-xl font-medium text-lg transition-all flex items-center justify-center gap-2 ${
                !image 
                  ? 'bg-slate-700 text-slate-500 cursor-not-allowed'
                  : 'bg-blue-600 hover:bg-blue-500 text-white shadow-[0_0_20px_rgba(37,99,235,0.4)]'
              }`}
            >
              {loading ? (
                <>
                  <Loader2 className="animate-spin" />
                  Analyzing Patient Scan...
                </>
              ) : (
                <>
                  <FileText />
                  Generate AI Report
                </>
              )}
            </button>
          </div>
        </div>

        {/* Right Column: Output */}
        <div className="space-y-6">
          <div className="bg-slate-800/80 border border-slate-700 rounded-2xl p-8 h-full flex flex-col shadow-xl">
            <h2 className="text-xl font-semibold mb-6 flex items-center gap-2 border-b border-slate-700 pb-4">
              <CheckCircle2 className="text-emerald-400" />
              Diagnostic Results
            </h2>

            {!result && !loading && !error && (
              <div className="flex-1 flex flex-col items-center justify-center text-slate-500 text-center">
                <FileText size={48} className="mb-4 opacity-20" />
                <p>Awaiting radiograph submission.</p>
                <p className="text-sm mt-2">Results and generated impressions will appear here.</p>
              </div>
            )}

            {loading && (
              <div className="flex-1 flex flex-col items-center justify-center text-blue-400 space-y-4">
                <div className="relative">
                  <div className="absolute inset-0 border-4 border-blue-500/30 rounded-full animate-ping"></div>
                  <Loader2 size={48} className="animate-spin relative z-10" />
                </div>
                <p className="animate-pulse">Neural networks are processing...</p>
              </div>
            )}

            {error && (
              <div className="bg-red-500/10 border border-red-500 text-red-400 p-4 rounded-xl">
                ⚠️ {error}
              </div>
            )}

            {result && !loading && (
              <div className="flex-1 flex flex-col hide-scrollbar overflow-y-auto">
                <div className="grid grid-cols-2 gap-4 mb-8">
                  <div className="bg-slate-900/50 p-4 rounded-xl border border-slate-700/50">
                    <p className="text-slate-400 text-sm mb-1">Primary Detection</p>
                    <p className="text-2xl font-bold text-white capitalize">{result.disease}</p>
                  </div>
                  <div className="bg-slate-900/50 p-4 rounded-xl border border-slate-700/50">
                    <p className="text-slate-400 text-sm mb-1">AI Confidence</p>
                    <p className="text-2xl font-bold text-emerald-400">{result.confidence}%</p>
                  </div>
                </div>

                <div className="flex-1 bg-slate-900/80 rounded-xl p-5 border border-slate-700">
                  <p className="text-sm text-blue-400 font-semibold mb-2 uppercase tracking-wider">Clinical Impression</p>
                  <p className="text-slate-200 leading-relaxed text-lg whitespace-pre-wrap">{result.impression}</p>
                </div>

                <button 
                  onClick={handleDownload}
                  className="mt-6 w-full bg-slate-700 hover:bg-slate-600 text-white py-3 rounded-xl font-medium transition-colors flex items-center justify-center gap-2"
                >
                  <Download size={20} />
                  Download Official PDF v1
                </button>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
