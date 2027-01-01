library(DBI)
library(tidyverse)
library(RSQLite)
library(data.table)
library(lubridate)
library(corrplot)
library(rpart)
library(rpart.plot)  
library(randomForest) 
library(class)
library(MASS)
library(pROC)
library(caret)
library(yardstick)
library(catboost)
# Author: Andrew Oh
# Final Project CSC203, Fall 2025, ECSU
# Dataset link: https://www.kaggle.com/datasets/alexgude/california-traffic-collision-data-from-switrs/data

## A. Data Loader ##
connect <- dbConnect(RSQLite::SQLite(), dbname="switrs.sqlite")
dbListTables(connect)

dbCollisions <- dbGetQuery(connect, "SELECT * FROM collisions")
dbVictims <- dbGetQuery(connect, "SELECT * FROM victims")
dbParties <-dbGetQuery(connect, "SELECT * FROM parties")

head(dbVictims)
head(dbCollisions)
head(dbParties)

dbDisconnect(connect)

# Using inner join due to matching IDs
dbCV <- inner_join(dbCollisions, dbVictims, by="case_id")
head(dbCV)

rm(dbCollisions)
rm(dbVictims)
gc()

# Filter to include only motorcycle accidents
dbCV_filtered <- dbCV |> filter(motorcycle_collision == "1")
head(dbCV_filtered)

# Join by Case ID and Party Number
dbCVP <- inner_join(dbCV_filtered, dbParties, by=c("case_id","party_number"))
head(dbCVP)

rm(dbCV)
rm(dbCV_filtered)
rm(dbCVTidy)
rm(dbParties)
gc()

## B. Data Inspection ##
print(summary(dbCVP))
print(dim(dbCVP))
print(colSums(is.na(dbCVP)))

## C. Data Type Validation ##
# Accident Severity (Injury) to factor
severity <- c("fatal",
            "severe injury",
            "other injury",
            "pain",
            "property damage only"
)
dbCVPFactor <- dbCVP
dbCVPFactor$collision_severity <- factor(dbCVP$collision_severity, levels = severity)

# Injury Severity as Factor
table(dbCVP$victim_degree_of_injury)
injury <- c("killed",
            "severe injury",
            "other visible injury",
            "complaint of pain",
            "suspected serious injury",
            "suspected minor injury",
            "possible injury",
            "no injury"
)
dbCVPFactor$victim_degree_of_injury <- factor(dbCVP$victim_degree_of_injury, levels = injury)
class(dbCVPFactor$victim_degree_of_injury)
table(dbCVPFactor$victim_degree_of_injury)

# Collision date to datetime class, and new month column from date variable
dbCVPFactor$collision_date <- as.Date(dbCVPFactor$collision_date, format = "%Y-%m-%d")
dbCVPFactor <- dbCVPFactor |> mutate(collision_month = (month(collision_date, label = TRUE, abbr = FALSE)))
class(dbCVPFactor$collision_month)

# Collision time to time class
dbCVPFactor$collision_time <- hms(dbCVPFactor$collision_time)
class(dbCVPFactor$collision_time)

summary(dbCVPFactor)

## D. Problem Definition ##
# Research Question:
# How can we predict the severity of injuries in a motorcycle crash?
# Target Variable:
# - victim_degree_of_injury

# Target variable is coded as categorical with levels (factor)
# Predict the target variable from a selection of explanatory variables 
# Explanatory variables serve as environmental, and human factors in crash
# In essence, this model predicts how risky certain conditions and behaviors are, related to motorcycle riding

# Check for NA target variable
print(sum(is.na(dbCVPFactor$victim_degree_of_injury)))
# Filter to those without NA 
# Pruning not necessary, no NA values

# Change months to full month names, then to factor
dbMotorcycleAccidents$collision_month <- month.name[dbMotorcycleAccidents$collision_month]
months <- c("January",
            "Feburary",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "Septmember",
            "October",
            "November",
            "December"
)

dbMotorcycleAccidents$collision_month <- factor(dbMotorcycleAccidents$collision_month, levels = months)
# Recode alcohol involved to categorical
dbMotorcycleAccidents$alcohol_involved <- ifelse(is.na(dbMotorcycleAccidents$alcohol_involved), "No", "Yes")
dbMotorcycleAccidents <- dbMotorcycleAccidents |> select(-dbMotorcycleAccidents$alcohol_involved)

## E. Exploratory Data Analysis ##
table(dbMotorcycleAccidents$victim_degree_of_injury)
table(dbCVPFactor$victim_degree_of_injury)
table(dbCVP$victim_degree_of_injury)

plot1 <- ggplot(data = dbMotorcycleAccidents, aes(x = collision_month, )) +
        geom_bar() +
        labs(title = "Motorcycle Accident Victims by Month in California, 2001-2020",
             x = "Month",
             y = "Number of Victims") +
        theme_light()
plot1
# Bar graph of victims by month show expected results, with most motorcycle accidents occuring in the summer months, where riding weather is favorable

plot2 <- ggplot(data = dbMotorcycleAccidents, aes(alcohol_involved, type_of_collision)) +
  geom_count() +
  labs(title = "Motorcycle Accident Victims by Collision Type and Alcohol Involvement, 2001-2020",
       x = "Alcohol Involvement",
       y = "Type of Collision") +
  theme_light()
plot2
# Numbers of victims in types of collision by alcohol involvement
# Somewhat surprising at first, as there are many more non alcohol involved accidents iin several types of collisions, however this more likely points
# to more sober drivers on the road than drunk

plot3 <- ggplot(data = dbMotorcycleAccidents, aes(cellphone_use_type, type_of_collision)) +
  geom_count() +
  labs(title = "Motorcycle Accident Victims by Collision Type and Phone Use, 2001-2020",
       x = "Phone Use",
       y = "Type of Collision") +
  theme_light()
plot3
# Similar to above, but with phone usage in accident
# Similar results to above, with most accidents not involving phone use, by numbers alone

plot4 <- ggplot(data = dbMotorcycleAccidents, aes(victim_age, injured_victims)) +
  geom_point() +
  geom_smooth() +
  labs(title = "Effect of Age on Number of Injured Victims, 2001-2020",
       x = "Age",
       y = "Number of Injured Victims") +
  theme_light()
plot4
# Scatter Plot of Age vs Injured Victims
# From the plot, no real relationship visible, meaning that age doesn't have a relationship with the severity of an incident. Majority of accidents
# contain 0-9 injured victims, which may be driven by the capacity of motorcycles and passenger cars

plot5 <- ggplot(data = dbMotorcycleAccidents, aes(victim_degree_of_injury)) +
  geom_bar() +
  labs(title = "Motorcycle Accident Victims by Degree of Injury in California, 2001-2020",
       x = "Month",
       y = "Number of Victims") +
  theme_light()
plot5
# Class distribution of victim_degree_of_injury
# Does not follow the normal curve, right skewed
# It is likely for motorcycle accidents to result in some injury (should create factorized graph)
# Mode of visible injuries, aligns with dangers of "road rash" from motorcycle injuries in real world

## F. Methodology Plan ##
# Imputing Missing Values:
# Since majority of variables are categorical, non-dropped columns with missing values will have to be examined for the number of missing values
# If missing values is under 10% of dataframe length, will drop rows with missing values
# Otherwise, will inspect class distribution, if somewhat even, will fill with mode
# Otherwise, will look into kNN modeling if variable is of great importance
# Filter to only relevant columns, and drop rows with any NA (Amount dropped although over 10%, still leaves plenty of data)
dbMotorcycleAccidentsDropped <- dbMotorcycleAccidents |> dplyr::select(collision_severity,
  primary_collision_factor,
  pedestrian_collision,
  bicycle_collision,
  motorcycle_collision,
  truck_collision,
  alcohol_involved,
  statewide_vehicle_type_at_fault,
  statewide_vehicle_type,
  victim_role,
  victim_sex,
  victim_seating_position,
  victim_ejected,
  at_fault,
  cellphone_use_type,
  movement_preceding_collision,
  vehicle_year,
  type_of_collision,
  hit_and_run,
  motor_vehicle_involved_with,
  road_surface,
  road_condition_1,
  lighting,
  victim_degree_of_injury
) |> na.omit()

dbMotorcycleAccidentsDropped <- dbMotorcycleAccidentsDropped |>
  mutate(
    across(where(is.character), as.factor)
  )

trimIndices <- createDataPartition(y = dbMotorcycleAccidentsDropped$victim_degree_of_injury, p = 0.013, list = FALSE, times = 1)
dbMotorcycleAccidentsTrimmed <- dbMotorcycleAccidentsDropped[trimIndices, ]

# Feature Engineering/Selection:
# Select explanatory variables that may be environmental or human factors that could influence injury severity in a crash
# Explanatory Variables:
# - Collision Severity
# - Primary_collision_factor (Vehicle code violation, other)
# - pcf_violation_category 
# - pedestrian_collision
# - bicycle_collision
# - motorcycle_collision
# - truck_collision
# - alcohol_involved
# - statewide_vehicle_type_at_fault
# - statewide_vehicle_type
# - victim_role
# - victim_sex
# - victim_seating_position
# - victim_safety_equipment_1/2 (Combine to create column of helmet use)
# - victim_ejected 
# - at_fault
# - cellphone_use_type
# - movement_preceding_collision
# - vehicle_year
# - type_of_collision
# - hit_and_run
# - motor_vehicle_involved_with
# - road_surface
# - road_condition_1
# - lighting

# Target Variable:
# - victim_degree_of_injury
cor_matrix <-cor(dbMotorcycleAccidents)
corrplot(cor_matrix, method = "circle", type = "upper")

# Modelling:
set.seed(123456789)
train_moto <- createDataPartition(dbMotorcycleAccidentsTrimmed$victim_degree_of_injury, p = 0.7, list = FALSE)
moto_train <- dbMotorcycleAccidentsTrimmed[train_moto, ]
moto_test <- dbMotorcycleAccidentsTrimmed[-train_moto, ]

# Decision Tree, since multi class classification problem
tree_model <- rpart(victim_degree_of_injury ~ ., data = moto_train, method = "class",
                    control = rpart.control(
                      maxdepth = 7,
                      minsplit = 20,
                      minbucket = 7,
                      cp = 0.01,
                      xval = 0
                    ))
print(tree_model)

# Visualization
rpart.plot(tree_model, extra = 2, main = "Decision Tree for Motorcycle Accidents")

# Predictions
tree_predictions <- predict(tree_model, newdata = moto_test, type = "class")

# Confusion matrix + Heat map
treeCM <- confusionMatrix(tree_predictions, moto_test$victim_degree_of_injury)
treeCMDf <- as.data.frame(treeCM$table)
colnames(treeCMDf) <- c("Prediction", "Reference", "Freq")
names(treeCMDf)
treeHeatMap <- ggplot(treeCMDf, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile() +
  geom_text(aes(label = Freq)) +
  scale_fill_gradient(low = "red", high = "blue") +
  labs(title = "Confusion Matrix Heatmap for Decision Tree",
       x = "Actual",
       y = "Predicted")
treeHeatMap

#ROC
probs <- predict(tree_model, newdata = moto_test, type = "prob")
treeROCDf <- probs |>
  as.data.frame() |>
  mutate(truth = moto_test$victim_degree_of_injury)
treeROC <- roc_auc(treeROCDf, truth = truth, !!!syms(colnames(probs)), estimator = "macro_weighted")
treeROC

#### Random Forest ####
rf_model <- randomForest(victim_degree_of_injury ~ ., data = moto_train, ntree = 500, mtry = 2)
print(rf_model)

importance(rf_model)
varImpPlot(rf_model, main = "Variable Importance")

# Confusion Matrix and heatmap
rf_predictions <- predict(rf_model, newdata = moto_test)
rfConfusionMatrix <- confusionMatrix(rf_predictions, moto_test$victim_degree_of_injury)
rfConfusionMatrixDf <- as.data.frame(rfConfusionMatrix$table)
names(rfConfusionMatrixDf)
colnames(rfConfusionMatrixDf) <- c("Prediction", "Reference", "Freq")
rfHeatMap <- ggplot(rfConfusionMatrixDf, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile() +
  geom_text(aes(label = Freq)) +
  scale_fill_gradient(low = "red", high = "blue") +
  labs(title = "Confusion Matrix Heatmap for Random Forest",
       x = "Actual",
       y = "Predicted")
rfHeatMap

#ROC
rfProbs <- predict(rf_model, newdata = moto_test, type = "prob")
rfROCDf <- probs |>
  as.data.frame() |>
  mutate(truth = moto_test$victim_degree_of_injury)
rfROC <- roc_auc(rfROCDf, truth = truth, !!!syms(colnames(probs)), estimator = "macro_weighted")
rfROC

#### Catboost classifier ####

train_pool <- catboost.load_pool(
  data = moto_train |> dplyr::select(-victim_degree_of_injury),
  label = moto_train$victim_degree_of_injury
)

test_pool <- catboost.load_pool(
  data = moto_test |> dplyr::select(-victim_degree_of_injury),
  label = moto_test$victim_degree_of_injury
)

cb_model <- catboost.train(
  train_pool,
  params = list(
    loss_function = "MultiClass",
    iterations = 1000,
    learning_rate = 0.05,
    depth = 6
  )
)

# Confusion Matrix and heatmap
cb_predictions <- catboost.predict(cb_model, test_pool, prediction_type = "Class")
cb_predictions <- as.factor(cb_predictions)
cb_predictions <- factor(cb_predictions, level = 0:(length(injury)-1), labels = injury)
cbConfusionMatrix <- confusionMatrix(cb_predictions, moto_test$victim_degree_of_injury)
cbConfusionMatrixDf <- as.data.frame(cbConfusionMatrix$table)
names(cbConfusionMatrixDf)
colnames(cbConfusionMatrixDf) <- c("Prediction", "Reference", "Freq")
cbHeatMap <- ggplot(cbConfusionMatrixDf, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile() +
  geom_text(aes(label = Freq)) +
  scale_fill_gradient(low = "red", high = "blue") +
  labs(title = "Confusion Matrix Heatmap for Catboost",
       x = "Actual",
       y = "Predicted")
cbHeatMap

#### Multiclassifier ROC plot ####
positiveClass <- "other visible injury"
truth_multiclass <- moto_test$victim_degree_of_injury
truth_bin <- if_else(
  truth_multiclass == positiveClass,
  positiveClass,
  "Other"
)
truth_bin <- factor(truth_bin, levels = c(positiveClass, "Other"))

dtProbMx <- predict(tree_model, newdata = moto_test, type = "prob")
dtProb <- as.data.frame(dtProbMx)
dt_roc_df <- dtProb |>
  transmute(
    truth = truth_bin,
    .pred = .data[[positiveClass]],
    model = "Decision Tree"
  )

rfProbMx <- predict(rf_model, newdata = moto_test, type = "prob")
rfProb <- as.data.frame(rfProbMx)
rf_roc_df <- rfProb |>
  transmute(
    truth = truth_bin,
    .pred = .data[[positiveClass]],
    model = "Random Forest"
  )

cbProbMx <- catboost.predict(cb_model, test_pool, prediction_type="Probability")
cbProb <- as.data.frame(cbProbMx)
colnames(cbProb) <- levels(moto_train$victim_degree_of_injury)
cb_roc_df <- cbProb |>
  transmute(
    truth = truth_bin,
    .pred = .data[[positiveClass]],
    model = "CatBoost"
  )

roc_input <- bind_rows(dt_roc_df, cb_roc_df, rf_roc_df)

roc_curves <- roc_input |>
  group_by(model) |>
  roc_curve(truth, .pred, event_level = "first")

roc_aucs <- roc_input |>
  group_by(model) |>
  roc_auc(truth, .pred, event_level = "first")

roc_aucs

ggplot(roc_curves, aes(x = 1 - specificity, y = sensitivity, color = model)) +
  geom_path(linewidth = 1) +
  geom_abline(linetype = "dashed") +
  coord_equal() +
  labs(
    title = paste("ROC curves for:", positiveClass, "vs all other classes"),
    x = "1 - Specificity",
    y = "Sensitivity",
    color = "Model"
  )
