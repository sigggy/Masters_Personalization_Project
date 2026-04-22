-- Manual recovery for stuck strongest_users locks.
-- Use these statements when a trainer process crashed and left rows locked.

-- Unlock all users currently locked by any worker.
UPDATE strongest_users
SET locked_by = NULL,
    status = 'idle',
    last_error = 'manual unlock',
    updated_at = NOW()
WHERE locked_by IS NOT NULL;

-- Unlock one user only.
-- Replace :user_id with your target user id in your SQL client.
UPDATE strongest_users
SET locked_by = NULL,
    status = 'idle',
    last_error = 'manual unlock',
    updated_at = NOW()
WHERE user_id = :user_id;

-- Hard reset all users (use when old adapter checkpoints were discarded).
-- This does more than unlock: it clears epoch/checkpoint progress so training
-- restarts from epoch 1 and does not try to load missing last_epoch_* tags.
UPDATE strongest_users
SET epochs_completed = 0,
    best_val_metric = NULL,
    best_epoch = NULL,
    best_lambda = NULL,
    is_active = TRUE,
    locked_by = NULL,
    status = 'idle',
    last_error = NULL,
    updated_at = NOW();

-- Hard reset one user only.
-- Replace :user_id with your target user id in your SQL client.
UPDATE strongest_users
SET epochs_completed = 0,
    best_val_metric = NULL,
    best_epoch = NULL,
    best_lambda = NULL,
    is_active = TRUE,
    locked_by = NULL,
    status = 'idle',
    last_error = NULL,
    updated_at = NOW()
WHERE user_id = :user_id;
