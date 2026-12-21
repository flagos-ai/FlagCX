# Both C++ and Unified IR exercise flush completion.
$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o $(filter %/device_api.device.o %/device_ir.device.o,$(DEVICE_OBJECTS)): \
    ../include/flush_completion.h ../include/flush_completion_kernel.h
ifeq ($(USE_DU)/$(DEVICE_API_BACKEND),1/shmem)
$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o: ../include/shmem_flush_completion.h
endif

# MUSA compiles a separate device image before embedding it in the host object.
$(OBJDIR)/device_api.o $(filter %/device_api.device.o,$(DEVICE_OBJECTS)): \
    ../include/device_fifo_publish.h ../include/device_fifo_publish_kernel.cuh \
    ../include/device_launch_status.h ../include/device_barrier_probe.h

$(OBJDIR)/device_ir.o $(filter %/device_ir.device.o,$(DEVICE_OBJECTS)): \
    ../include/device_ir_barrier.cuh ../include/device_launch_status.h
