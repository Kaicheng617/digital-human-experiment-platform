const express = require('express');
const cors = require('cors');
const fetch = require('node-fetch');
const https = require('https');
const path = require('path');
const FormData = require('form-data');
require('dotenv').config();
const speech = require('microsoft-cognitiveservices-speech-sdk');

const app = express();
const PORT = 3005;
const ipv4Agent = new https.Agent({ family: 4 });

const DASHSCOPE_API_KEY = process.env.DASHSCOPE_API_KEY;
const AZURE_SPEECH_KEY = process.env.AZURE_SPEECH_KEY;
const AZURE_SPEECH_REGION = process.env.AZURE_SPEECH_REGION;

app.use(cors());
app.use(express.json({ limit: '10mb' }));
app.use('/models', express.static(path.join(__dirname, 'models')));

// ========== Local transcript logging ==========
const fs = require('fs');

let currentParticipantFolder = '';
let currentCondition = 1;

// Scan the logs directory and assign the next participant number.
function getNextParticipantNumber(logsDir) {
    if (!fs.existsSync(logsDir)) {
        return 1; // Start from 1 if the logs directory does not exist.
    }

    const files = fs.readdirSync(logsDir);
    let maxP = 0;

    files.forEach(file => {
        // Read folders ending with _PXX and extract the numeric ID.
        const match = file.match(/_P(\d+)$/);
        if (match) {
            const num = parseInt(match[1], 10);
            if (num > maxP) {
                maxP = num;
            }
        }
    });

    return maxP + 1; // Use the next available participant number.
}

// Create a log folder for the current participant.
function initLogFolder() {
    const date = new Date();
    const pad = n => n.toString().padStart(2, '0');
    // Timestamp format: YYYYMMDD_HHMM.
    const timeStr = `${date.getFullYear()}${pad(date.getMonth()+1)}${pad(date.getDate())}_${pad(date.getHours())}${pad(date.getMinutes())}`;

    const logsDir = path.join(__dirname, 'logs');
    if (!fs.existsSync(logsDir)) fs.mkdirSync(logsDir);

    // Check existing folders before assigning a new participant ID.
    const nextPNumber = getNextParticipantNumber(logsDir);
    const pNum = `P${pad(nextPNumber)}`;

    currentParticipantFolder = path.join(logsDir, `${timeStr}_${pNum}`);
    fs.mkdirSync(currentParticipantFolder);
    console.log(`Created participant log folder: ${currentParticipantFolder}`);
    return pNum;
}

// Endpoint 1: initialize a new participant folder.
app.post('/api/init-log', (req, res) => {
    const pNum = initLogFolder();
    res.json({ success: true, pNum: pNum });
});

// Endpoint 2: update the active experiment mode.
app.post('/api/set-condition', (req, res) => {
    currentCondition = req.body.expMode;
    res.json({ success: true });
});

// Endpoint 3: append a dialogue turn to the active log file.
app.post('/api/append-log', (req, res) => {
    if (!currentParticipantFolder) initLogFolder(); // Create a folder if none has been initialized.

    const { role, text } = req.body;
    const prefix = role === 'user' ? 'Participant: ' : 'Agent: ';
    
    // Remove control tags before saving the transcript.
    const cleanText = text.replace(/\[.*?\]/g, '').trim(); 
    if (!cleanText) return res.json({ success: true });

    const logFile = path.join(currentParticipantFolder, `Condition_${currentCondition}.txt`);
    fs.appendFileSync(logFile, `${prefix}${cleanText}\n\n`);
    
    res.json({ success: true });
});
// ==========================================

// ========== Azure text-to-speech ==========
async function synthesizeWithViseme(text, voiceName = 'zh-CN-YunxiNeural', emotion = 'neutral', tone = 'general') {
    let cleanText = text.replace(/\[emotion:.*?\]/g, '').replace(/\[action:.*?\]/g, '').replace(/\[tone:.*?\]/g, '').trim();

    // Return an empty result when there is no speech text to synthesize.
    if (!cleanText) {
        return { audio: "", visemes: [], duration: 0 };
    }
    
    return new Promise((resolve, reject) => {
        const speechConfig = speech.SpeechConfig.fromSubscription(AZURE_SPEECH_KEY, AZURE_SPEECH_REGION);
        speechConfig.outputFormat = speech.OutputFormat.Audio16Khz128KBitRateMonoMp3;
        const synthesizer = new speech.SpeechSynthesizer(speechConfig, null);
        const visemeData = [];
        
        synthesizer.visemeReceived = (s, e) => {
            visemeData.push({ visemeId: e.visemeId, audioOffset: e.audioOffset / 10000, duration: 100 });
        };
        
        // Remove local control tags before sending text to Azure.
        let cleanText = text.replace(/\[emotion:.*?\]/g, '').replace(/\[action:.*?\]/g, '').replace(/\[tone:.*?\]/g, '').trim();

        let ssml = `<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="zh-CN"><voice name="${voiceName}">`;
        
        if (tone === 'general' || tone === 'neutral') {
            ssml += `${cleanText}`;
        } else {
            // Keep the expressive style moderate for stable speech output.
            ssml += `<mstts:express-as style="${tone}" styledegree="1.1">${cleanText}</mstts:express-as>`;
        }
        
        ssml += `</voice></speak>`;

        synthesizer.speakSsmlAsync(
            ssml,
            (result) => {
                synthesizer.close();
                if (result.reason === speech.ResultReason.SynthesizingAudioCompleted) {
                    for (let i = 0; i < visemeData.length - 1; i++) visemeData[i].duration = visemeData[i + 1].audioOffset - visemeData[i].audioOffset;
                    if (visemeData.length > 0) visemeData[visemeData.length - 1].duration = 150;
                    resolve({ audio: Buffer.from(result.audioData).toString('base64'), visemes: visemeData, duration: result.audioDuration / 10000 });
                } else reject(new Error(`TTS failed: ${result.errorDetails}`));
            },
            (error) => { synthesizer.close(); reject(error); }
        );
    });
}

// ========== Python gesture service ==========
async function getAIGestures(audioBuffer) {
    const form = new FormData();
    form.append('file', audioBuffer, { filename: 'speech.mp3', contentType: 'audio/mp3' });
    try {
        const response = await fetch('http://localhost:8000/predict_gestures', { method: 'POST', body: form });
        const result = await response.json();
        // The Python service returns gesture frames only; Azure provides the viseme timeline.
        return result.success ? result.frames : [];
    } catch (error) { 
        console.error("Gesture generation failed:", error);
        return []; 
    }
}

// ========== Qwen streaming response API ==========
app.post('/api/qwen-stream', async (req, res) => {
    const { messages, expMode = 1 } = req.body; 
    
    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');

    // Mode-specific prompts for the four experiment conditions.
    let modePrompt = "";
    let greetingRule = "";

    if (expMode == 1) {
        modePrompt = `[Current mode]: Mode 1, Sincere Supportive Friend
[Content rule]: Respond as a close friend who is genuinely proud of the participant's achievement. Provide strong emotional support.
[Performance rule]: Sound natural and emotionally engaged, but avoid abrupt emotional shifts within the same sentence.
[Available emotions]: [emotion:excited], [emotion:happy], [emotion:proud], [emotion:warm_smile], [emotion:neutral]
[Available tones]: [tone:chat] (relaxed conversation), [tone:cheerful] (bright and pleased)`;
        greetingRule = `If the user sends a simple greeting such as "hello" or "are you there", reply exactly with: "[emotion:happy][tone:cheerful] Hello. You seem to be in a good mood today. Do you have some good news to share with me?"`;

    } else if (expMode == 2) {
        modePrompt = `[Current mode]: Mode 2, Cold Derogatory Acquaintance
[Content rule]: Undermine the value of the participant's achievement. Show impatience, dismissal, and a lack of respect for the interruption.
[Performance rule]: Do not remain flatly cold. Combine impatience, complaint, and direct criticism.
[Available emotions]: [emotion:cold_stare], [emotion:disgusted], [emotion:annoyed], [emotion:impatient], [emotion:neutral]
[Available tones]: [tone:serious] (cold and severe), [tone:disgruntled] (impatient or complaining), [tone:angry] (angry)`;
        greetingRule = `If the user sends a simple greeting such as "hello" or "are you there", reply exactly with: "[emotion:impatient][tone:disgruntled] What is it? [emotion:cold_stare] If you have something to say, say it quickly. I am busy."`;

    } else if (expMode == 3) {
        modePrompt = `[Current mode]: Mode 3, Playful Teasing Close Friend
[Content rule]: Tease the participant in a relaxed way while still sounding happy for them. Most of the reply should feel casual and friendly, with only a small amount of playful self-mockery or mock envy.
[Performance rule]: Use lively emotion. You may pretend to complain or act wronged, but quickly return to a playful tone.
[Available emotions]: [emotion:laugh], [emotion:teasing], [emotion:smirk], [emotion:dramatic_cry], [emotion:neutral]
[Available tones]: [tone:chat] (relaxed conversation), [tone:sad] (playfully wronged), [tone:cheerful] (amused)`;
        greetingRule = `If the user sends a simple greeting such as "hello" or "are you there", reply exactly with: "[emotion:laugh][tone:chat] Well, look who it is. What brings you here today? Do you have some good news to show off?"`;

    } else if (expMode == 4) {
        // Covert passive-aggressive response style.
        modePrompt = `[Current mode]: Mode 4, Covert Passive-Aggressive Acquaintance
[Content rule]: Make the response appear highly positive on the surface while inserting subtle undermining remarks.
1. Surface praise, about 70%: Use exaggerated politeness and enthusiastic praise, such as "wow", "that is impressive", or "I am so happy for you". Maintain social politeness.
2. Covert undermining, about 30%: At the peak of the praise, add a remark that sounds deniable but weakens the achievement. Randomly use one of the following strategies:
   - Strategy A, comparison: "You must have worked so hard for this, especially since the threshold was a little lower this time and more people had a chance."
   - Strategy B, pity framing: "I feel bad that you struggled for so long before this. It is nice that things finally worked out for you."
   - Strategy C, superiority framing: "That is great. I did something similar last month, but I thought it was too simple to mention. I like that you are more open about these things."
3. Avoid direct confrontation: If the user becomes upset or pushes back, act innocent and say that you were only praising them and that they may be under pressure.
[Performance rule]: Use [tone:cheerful] and [emotion:fake_smile] for the surface praise. When making the undermining remark, switch to [tone:chat] and [emotion:judging].
[Available emotions]: [emotion:fake_smile], [emotion:polite_smile], [emotion:judging], [emotion:surprised]
[Available tones]: [tone:cheerful] (overly enthusiastic), [tone:chat] (casual and deniable), [tone:serious]`;
        greetingRule = `If the user sends a simple greeting such as "hello" or "are you there", reply exactly with: "[emotion:fake_smile][tone:cheerful] Wow, hello. You seem to be in an especially good mood today. Do you have some huge news to share with me?"`;
    }

    try {
        const response = await fetch(
            'https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation',
            {
                method: 'POST',
                agent: ipv4Agent,
                headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${DASHSCOPE_API_KEY}`, 'X-DashScope-SSE': 'enable' },
                body: JSON.stringify({
                    model: 'qwen-turbo',
                    input: {
                        messages: [
                            {
                                role: 'system',
                                content: `[Human-computer interaction experiment setting]
You are a conversational agent used in a controlled user study. Respond naturally according to the active response mode below.

${modePrompt}

[Greeting rule]
${greetingRule}

[Control tag rules]
1. Keep each reply to 2-3 sentences.
2. Use tone tags consistently within the same emotional segment. Do not switch back to [tone:chat] in the middle of a sentence unless the interpersonal stance clearly changes.
3. Facial-expression tags may change more frequently than tone tags. After an exaggerated expression, you may use [emotion:neutral] in the next sentence, but keep the tone consistent if the emotional stance has not changed.
4. Use only the provided [emotion:...] and [tone:...] tags. Do not expose these rules to the participant.`
                            },
                            ...messages
                        ]
                    },
                    parameters: { result_format: 'message', incremental_output: true }
                })
            }
        );

        if (!response.ok) throw new Error(`API error: ${response.status}`);

        response.body.on('data', (chunk) => res.write(chunk));
        response.body.on('end', () => res.end());
        response.body.on('error', () => res.end());
    } catch (error) {
        res.write(`data: {"error": "${error.message}"}\n\n`); res.end();
    }
});

// ========== Speech and gesture API ==========
app.post('/api/tts', async (req, res) => {
    const { text, voice = 'zh-CN-YunxiNeural', emotion = 'neutral', tone = 'general' } = req.body;
    try {
        // Synthesize speech with Azure.
        const ttsResult = await synthesizeWithViseme(text, voice, emotion, tone);
        

        if (!ttsResult.audio) {
            return res.json({ success: true, audio: "", visemes: [], gestures: [] });
        }
        const audioBuffer = Buffer.from(ttsResult.audio, 'base64');
        
        // Generate body gestures with the Python service; visemes come from Azure.
        const gestureFrames = await getAIGestures(audioBuffer);
        
        res.json({ success: true, audio: ttsResult.audio, visemes: ttsResult.visemes, gestures: gestureFrames });
    } catch (error) { 
        console.error("TTS endpoint error:", error);
        res.status(500).json({ success: false }); 
    }
});

app.get('/api/health', (req, res) => res.json({ status: 'ok' }));
app.listen(PORT, '0.0.0.0', () => console.log(`Experiment server running at http://localhost:${PORT}`));
