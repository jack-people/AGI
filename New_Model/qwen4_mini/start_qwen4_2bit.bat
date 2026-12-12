@echo off
rem Start the Qwen4-35B-A3B 2-bit model locally with llama.cpp.
rem The first request after startup is slow while experts are copied to the GPU cache.
rem Open http://127.0.0.1:9931 in a browser once the log shows "listening on".
cd /d "%~dp0"
echo Starting Qwen4-35B-A3B (2-bit). Open http://127.0.0.1:9931 in a browser.
runtime\llama.cpp\llama-server.exe --model "quantized\UD-IQ2_XS\Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf" --load-mode mmap --lazy-mode on -ngl 99 --cpu-moe -ot "per_layer_token_embd=CPU" --moe-cache-mib 4096 --host 127.0.0.1 --port 9931 -c 4096 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
pause
