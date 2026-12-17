package main

import (
	"flag"
	"fmt"
	"log"

	"github.com/mattn/go-litert"
)

func bin(n int, numDigits int) []float32 {
	f := make([]float32, numDigits)
	for i := 0; i < numDigits; i++ {
		f[i] = float32(n >> i & 1)
	}
	return f
}

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func display(v []float32, i int) {
	switch argmax(v) {
	case 0:
		fmt.Println(i)
	case 1:
		fmt.Println("Fizz")
	case 2:
		fmt.Println("Buzz")
	case 3:
		fmt.Println("FizzBuzz")
	}
}

func main() {
	modelPath := flag.String("model", "fizzbuzz_model.tflite", "path to model file")
	flag.Parse()

	// Only errors: by default the runtime logs every accelerator it probes.
	env, err := litert.NewEnvironment(litert.WithMinLogSeverity(litert.LogError))
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, *modelPath)
	if err != nil {
		log.Fatal("cannot load model: ", err)
	}
	defer model.Close()

	// Run on the CPU through XNNPACK, LiteRT's default CPU kernels.
	options, err := litert.NewOptions()
	if err != nil {
		log.Fatal(err)
	}
	defer options.Close()
	if err := options.SetHardwareAccelerators(litert.AcceleratorCPU); err != nil {
		log.Fatal(err)
	}
	if err := options.SetCPUOptions(litert.CPUOptions{KernelMode: litert.CPUKernelModeDelegate}); err != nil {
		log.Fatal(err)
	}

	cm, err := litert.NewCompiledModel(env, model, options)
	if err != nil {
		log.Fatal("cannot compile model: ", err)
	}
	defer cm.Close()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}

	for i := 1; i <= 100; i++ {
		if err := litert.Write(inputs[0], bin(i, 7)); err != nil {
			log.Fatal(err)
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Fatal("cannot run model: ", err)
		}
		p, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Fatal(err)
		}
		display(p, i)
	}
}
