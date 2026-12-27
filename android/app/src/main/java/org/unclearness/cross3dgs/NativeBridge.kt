package org.unclearness.cross3dgs

import android.view.Surface

object NativeBridge {
    init {
        System.loadLibrary("cross3dgs_android")
    }

    interface Listener {
        fun onLog(line: String)
        fun onProgress(iteration: Int, total: Int, loss: Float,
                       elapsedSeconds: Double)
        fun onFinished(exitCode: Int, message: String, plyPath: String)
    }

    external fun queryDeviceCaps(): String
    external fun startInstantTraining(
        sceneDir: String, outputDir: String, imageDir: String, sparseDir: String,
        updates: Int, capacity: Int, pairCapacity: Int, seed: Int,
        previewEvery: Int, panels: Boolean,
    ): Boolean
    /** [viewLimit] caps the training views used (0 = all installed). */
    external fun startTraining(sceneDir: String, outputDir: String,
                               imageDir: String, sparseDir: String,
                               iterations: Int, viewLimit: Int,
                               progressEvery: Int,
                               stochasticSamples: Int, ssimWeight: Float,
                               initCheckpoint: String,
                               shDegree: Int, densityStrategy: String,
                               gaussianCapacity: Int,
                               viewOrder: String, adamMoments: String,
                               fullImageSsim: Boolean,
                               mcmcCloneOffset: Float,
                               mcmcGradientSampling: Float,
                               forceAtomicFreeExact: Boolean,
                               backwardCandidate: String): Boolean
    /**
     * Sets the training-view sampling seed for the next run (default 42,
     * the historical compile-time value). Returns false while a run is
     * active.
     */
    external fun setTrainingViewSeed(value: Int): Boolean

    external fun setInitSeed(value: Int): Boolean

    /** Opt-in speedup bitmask (1 tile cull, 2 tile SSIM, 4 bf16 SR, 8 sparse Adam, 16 stride 2). */
    external fun setPerfFlags(value: Int): Boolean

    external fun setTileBinCapacity(value: Int): Boolean

    /** Speed mode: quality | normal | fast (default; cross3dgs/speed_mode.h). */
    external fun setSpeedMode(value: String): Boolean

    external fun requestStop()
    /**
     * Bounded failure probe (subgroup_radix | cas_scatter |
     * batched_hang | per_splat_scatter) or the safe
     * conformance_<candidate> matrix. Failure probes enable one
     * normally rejected schedule candidate on a
     * minimal synthetic workload; the host harness bounds it with a
     * watchdog. Never part of training.
     */
    external fun runScheduleProbe(probeMode: String,
                                  outputDir: String): Boolean
    external fun isRunning(): Boolean
    external fun setSurface(surface: Surface?)
    external fun selectResult(viewIndex: Int, target: Boolean): Boolean
    external fun setListener(listener: Listener?)
}
