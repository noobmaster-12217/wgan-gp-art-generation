const express = require('express');
const multer = require('multer');
const { spawn } = require('child_process');
const path = require('path');
const cors = require('cors');
const fs = require('fs');

const app = express();
app.use(cors());
app.use(express.static('public'));
app.use('/outputs', express.static(path.join(__dirname, 'outputs')));

const upload = multer({ dest: 'uploads/' });
if (!fs.existsSync('outputs')) fs.mkdirSync('outputs');

// 1. Санамсаргүй шинэ уран зураг үүсгэх (/api/generate)
app.post('/api/generate', (req, res) => {
    const outputFilename = `gen_${Date.now()}.png`;
    const outputPath = path.join(__dirname, 'outputs', outputFilename);

    // 'generate' гэсэн горимыг эхний аргумент болгож дамжуулна
    const pythonProcess = spawn('py', ['-3.14', 'inference.py', 'generate', outputPath]);

    pythonProcess.on('error', (err) => {
        console.error('Failed to start Python process:', err);
        return res.status(500).json({ error: 'Failed to start Python process.' });
    });

    pythonProcess.stdout.on('data', (data) => console.log(`Python stdout: ${data}`));
    pythonProcess.stderr.on('data', (data) => console.error(`Python stderr: ${data}`));

    pythonProcess.on('close', (code) => {
        if (code === 0) {
            res.json({ success: true, artUrl: `/outputs/${outputFilename}` });
        } else {
            console.error(`Python process exited with code ${code}`);
            res.status(500).json({ error: 'Failed to generate artwork.' });
        }
    });
});

// 2. Хэрэглэгчийн зургийг уран зураг болгож хувиргах (/api/transform)
app.post('/api/transform', upload.single('photo'), (req, res) => {
    if (!req.file) return res.status(400).json({ error: 'No file uploaded.' });

    const inputPath = req.file.path;
    const outputFilename = `art_${Date.now()}.png`;
    const outputPath = path.join(__dirname, 'outputs', outputFilename);

    // 'transform' гэсэн горимыг эхний аргумент болгож дамжуулна
    const pythonProcess = spawn('py', ['-3.14', 'inference.py', 'transform', inputPath, outputPath]);

    pythonProcess.on('error', (err) => {
        console.error('Failed to start Python process:', err);
        if (fs.existsSync(inputPath)) fs.unlinkSync(inputPath);
        return res.status(500).json({ error: 'Failed to start Python process.' });
    });

    pythonProcess.stdout.on('data', (data) => console.log(`Python stdout: ${data}`));
    pythonProcess.stderr.on('data', (data) => console.error(`Python stderr: ${data}`));

    pythonProcess.on('close', (code) => {
        if (fs.existsSync(inputPath)) fs.unlinkSync(inputPath);

        if (code === 0) {
            res.json({ success: true, artUrl: `/outputs/${outputFilename}` });
        } else {
            console.error(`Python process exited with code ${code}`);
            res.status(500).json({ error: 'Image processing failed.' });
        }
    });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`Node server running on http://localhost:${PORT}`));